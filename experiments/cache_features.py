"""Stage 1 (slow, run once): embed every pool the sweep will ever need.

The cost of the (alpha, delta) grid is almost entirely
image -> feature: decoding the pools, warping them once per degradation level,
and pushing three backbones over every warped pool. The scoring on top is
seconds. While a NEW METRIC is being written the features never change, so
they are extracted once here and the grid is then re-scored in minutes by
``sweep.py``.

WHAT IS CACHED, AND WHY THAT IS EXACT

  * ``ref``          features of the fixed reference set Pr            (n, D)
  * ``anom``         features of the anomaly pool, max_alpha * n rows  (m, D)
  * ``deg_<delta>``  features of the inlier pool warped at that level  (n, D)

The degradation is applied HERE, in PIXEL SPACE, once per delta -- the same
``degrade_uint8`` call the real sweep makes, with a generator re-seeded to
``--seed`` for every level so the displacement field is one common realisation
whose amplitude the delta axis scales. Nothing about the warp is approximated in
feature space; a cached ``deg_<delta>`` is literally the features of the warped
images.

The alpha axis needs no per-level cache. Contamination is nested by prefix
slicing, so cell ``(alpha, delta)`` is

    concat(deg_<delta>[:n - round(alpha*n)],  anom[:round(alpha*n)])

and one anomaly matrix of ``max_alpha * n`` rows covers every contamination
level exactly, because embedding is per-sample and stateless: a slice of the
features equals the features of the slice.

Run::

    python experiments/cache_features.py                     # scenario B, CLIP, n=10000
    python experiments/cache_features.py --deltas 6 7 8      # append two new levels

Outputs, under ``--cache-dir``::

    <scenario>_<backbone>_n<N>_seed<S>.npz         the feature matrices
    <scenario>_<backbone>_n<N>_seed<S>_meta.json   config + the delta -> s table
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tailgen.data.registry import PAIRS, get_dataset
from tailgen.degradation import default_sigma, degrade_uint8, displacement_pct, s_for_pct
from tailgen.features.extractors import get_extractor, list_extractors, needs_scenario
from tailgen.data.registry import list_pairs
from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
from tailgen.features.embed import embed
from tailgen.materialize import materialize

DEFAULT_DELTAS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def cache_paths(cache_dir: str, scenario: str, backbone: str, n: int, seed: int):
    stem = os.path.join(cache_dir, f"{scenario}_{backbone}_n{n}_seed{seed}")
    return stem + ".npz", stem + "_meta.json"


def dkey(d: float) -> str:
    """Stable array name for a delta. ``0.5 -> 'deg_0.5'``, ``2.0 -> 'deg_2'``."""
    return "deg_" + (f"{d:g}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="ood-scenes", choices=list_pairs())
    p.add_argument("--backbone", default="clip", choices=list_extractors(),
                   help="Any registered extractor. A DOMAIN-TRAINED one (dae) is "
                        "per-scenario: its checkpoint is looked up by --scenario and "
                        "must exist, so train it first with "
                        "experiments/train_domain_encoder.py.")
    p.add_argument("--n", type=int, default=10000, help="Size of Pr and of every Pg.")
    p.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS,
                   help="Degradation levels to cache, mean warp displacement as %% of "
                        "image width. Levels already cached are skipped.")
    p.add_argument("--max-alpha", type=float, default=0.1,
                   help="Largest contamination the sweep will ask for; sets how many "
                        "anomaly features are stored. Every smaller alpha is a prefix.")
    p.add_argument("--k", type=int, default=5, help="Recorded in the meta only.")
    p.add_argument("--split", default="train")
    p.add_argument("--ood_split", default=None)
    p.add_argument("--canonical_mode", default=None, choices=["crop", "stretch"],
                   help="Default: the scenario's own mode (crop, except attribute-bald).")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    p.add_argument("--ckpt-dir", default=None,
                   help="Where domain-trained checkpoints live (default: "
                        "$TAILGEN_CKPT or ./checkpoints). Ignored by the pretrained "
                        "backbones, which have no checkpoint of ours.")
    p.add_argument("--force", action="store_true", help="Rebuild from scratch.")
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.cache_dir, exist_ok=True)
    npz_path, meta_path = cache_paths(args.cache_dir, args.scenario, args.backbone,
                                      args.n, args.seed)
    t0 = time.time()
    tag = f"[cache {args.scenario}/{args.backbone}@{device}]"

    scenario, N = args.scenario, args.n
    size = CANONICAL_SIZES[scenario]
    cmode = canonical_mode_for(scenario, args.canonical_mode)
    sigma = default_sigma(size)
    deltas = sorted(set(float(d) for d in args.deltas))
    s_of = {d: s_for_pct(d, size, sigma) for d in deltas}
    max_anom = int(round(args.max_alpha * N))

    # ---- what is already on disk -------------------------------------------
    have: dict[str, np.ndarray] = {}
    meta = {}
    if os.path.exists(npz_path) and not args.force:
        with np.load(npz_path) as z:
            have = {k: z[k] for k in z.files}
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
        # A cache built under different pool settings is not the same cache.
        for key, val in (("split", args.split), ("ood_split", args.ood_split),
                         ("canonical_mode", cmode), ("size", size)):
            if key in meta and meta[key] != val:
                raise SystemExit(
                    f"{tag} existing cache has {key}={meta[key]!r}, requested {val!r}. "
                    f"Rerun with --force, or point --cache-dir elsewhere."
                )
        print(f"{tag} found {npz_path} with {sorted(have)}", flush=True)

    need_ref = "ref" not in have
    need_anom = max_anom > 0 and len(have.get("anom", ())) < max_anom
    todo = [d for d in deltas if dkey(d) not in have]
    # The arrays and the meta are two writes, and a crash between them leaves a
    # complete cache with no provenance -- no model_id, so the guard above cannot
    # tell which weights produced it, and no levels table, so the sweep records
    # s_in as NaN. Treat that as work: falling through embeds nothing (every
    # need_* is false) and rewrites both files, which costs one savez.
    need_meta = not os.path.exists(meta_path) or "model_id" not in meta
    if not (need_ref or need_anom or todo or need_meta):
        print(f"{tag} nothing to do -- cache already covers "
              f"deltas={deltas} max_alpha={args.max_alpha}", flush=True)
        return
    if need_meta and not (need_ref or need_anom or todo):
        print(f"{tag} arrays complete, meta missing -- rewriting metadata only",
              flush=True)

    print(f"{tag} res={size}/{cmode} sigma={sigma:.2f}px  new deltas={todo}  "
          f"s_in={[round(s_of[d], 2) for d in todo]}  "
          f"ref={need_ref} anom={need_anom}", flush=True)

    # ---- pools: Pr and the inlier pool disjoint, from one seeded shuffle ----
    pair = PAIRS[scenario]
    inlier_ds = get_dataset(pair.inlier, split=args.split)
    ood_ds = get_dataset(pair.ood, split=args.ood_split or args.split)
    if 2 * N > len(inlier_ds):
        raise SystemExit(f"{tag} need {2*N} inliers for two disjoint sets, "
                         f"{pair.inlier} has {len(inlier_ds)}")
    if max_anom > len(ood_ds):
        raise SystemExit(f"{tag} max_alpha={args.max_alpha} needs {max_anom} anomalies, "
                         f"{pair.ood} has {len(ood_ds)}")

    mk = dict(canonical_size=size, canonical_mode=cmode, seed=args.seed,
              num_workers=args.workers, verbose=False)
    # A domain-trained backbone is one procedure per scenario, so it is handed the
    # scenario; the pretrained ones are one model for all of them and are not.
    # Driven by the extractor's own needs_scenario flag, so registering another
    # pretraining procedure needs no edit here.
    fe_kwargs = dict(device=device)
    if needs_scenario(args.backbone):
        fe_kwargs.update(scenario=scenario, ckpt_dir=args.ckpt_dir)
    fe = get_extractor(args.backbone, **fe_kwargs)
    # Read off the extractor NOW, not at meta-writing time: `fe` is deleted after
    # the last pool is embedded, to free the device before np.savez, and the meta
    # block is written after that.
    model_id = getattr(fe, "model_id", args.backbone)
    ckpt_meta = getattr(fe, "checkpoint_meta", None)
    # THE WEIGHTS ARE PART OF THE CACHE'S IDENTITY. For a pretrained backbone the
    # hub id settles it. For a domain-trained one, model_id carries the weight
    # sha, and two runs of the same architecture on the same reference set have
    # different ones -- so extending a cache with features from a different
    # encoder has to be an error rather than a silent mixture of two spaces.
    if meta.get("model_id") not in (None, model_id):
        raise SystemExit(
            f"{tag} existing cache was built with model_id={meta['model_id']!r}, this "
            f"run has {model_id!r}. These are different feature spaces. Rerun with "
            f"--force, or point --cache-dir elsewhere.")

    if need_ref:
        ref = materialize(inlier_ds, n=N, offset=0, **mk)
        have["ref"] = embed(ref, fe, args.batch_size, device)
        del ref
        print(f"{tag} ref embedded {have['ref'].shape} ({time.time()-t0:.0f}s)", flush=True)

    if need_anom:
        anom = materialize(ood_ds, n=max_anom, offset=0, **mk)
        have["anom"] = embed(anom, fe, args.batch_size, device)
        del anom
        print(f"{tag} anom embedded {have['anom'].shape} ({time.time()-t0:.0f}s)", flush=True)
    elif max_anom == 0 and "anom" not in have:
        have["anom"] = np.zeros((0, have["ref"].shape[1]), dtype=np.float32)

    if todo:
        pool = materialize(inlier_ds, n=N, offset=N, **mk)
        print(f"{tag} inlier pool {tuple(pool.shape)} ({time.time()-t0:.0f}s)", flush=True)
        for d in todo:
            # ONE seed for the whole delta axis, not seed + f(delta) -- identical
            # across every backbone and scenario. The warp field is
            # blur(randn) * s: the noise is the DIRECTION, s = s_of[d] the
            # AMPLITUDE. Re-seeding per level would draw an independent direction
            # for every row, so a step along delta would change both the strength
            # and the realisation of the deformation, and the differences the
            # iso-contours are interpolated from would carry the field's variance.
            # Re-seeding per level HERE would additionally make an appended delta
            # inconsistent with the ones cached earlier.
            g = torch.Generator(device=device).manual_seed(args.seed)
            warped = degrade_uint8(pool, s_of[d], sigma=sigma, device=device, generator=g)
            have[dkey(d)] = embed(warped, fe, args.batch_size, device)
            del warped
            print(f"{tag} delta={d:g}% embedded ({time.time()-t0:.0f}s)", flush=True)
        del pool

    del fe
    torch.cuda.empty_cache()

    # ---- write ---------------------------------------------------------------
    # np.savez cannot append, so the merged dict is rewritten whole. Via a temp
    # file: a Ctrl-C mid-write must not leave a truncated cache behind.
    tmp = npz_path + ".tmp.npz"
    np.savez(tmp, **have)
    os.replace(tmp, npz_path)

    cached_deltas = sorted(float(k[len("deg_"):]) for k in have if k.startswith("deg_"))
    meta = {
        "scenario": scenario, "backbone": args.backbone,
        "model_id": model_id,
        "dim": int(have["ref"].shape[1]), "n": N, "seed": args.seed,
        "split": args.split, "ood_split": args.ood_split,
        "canonical_mode": cmode, "size": size, "sigma_px": sigma,
        "sigma_pct_of_width": 100.0 * sigma / size,
        "max_alpha": args.max_alpha, "n_anom": int(len(have["anom"])),
        # None for the pretrained backbones; for a domain-trained one, the full
        # provenance of the encoder -- weight sha, architecture, recipe, and the
        # hash of the exact reference pool it was fitted on.
        "checkpoint": ckpt_meta,
        "k": args.k, "batch_size": args.batch_size,
        "deltas": cached_deltas,
        # the degradation axis, same content as the real run's levels_<sc>.csv,
        # so a mis-scaled sweep is visible without opening the arrays
        "levels": [{"delta_pct": d, "s_in": s_for_pct(d, size, sigma),
                    "check_pct": displacement_pct(s_for_pct(d, size, sigma), size, sigma)}
                   for d in cached_deltas],
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    mb = os.path.getsize(npz_path) / 1e6
    print(f"{tag} done in {(time.time()-t0)/60:.1f} min -> {npz_path} "
          f"({mb:.0f} MB, deltas={cached_deltas}, n_anom={meta['n_anom']})", flush=True)


if __name__ == "__main__":
    main()
