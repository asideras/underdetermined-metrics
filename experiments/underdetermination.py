"""Underdetermination sweep: one metric value, many distinct failure modes.

THE CLAIM. A generative model can fail in two qualitatively different ways:

  * **contamination** -- a fraction ``alpha`` of its samples are anomalies,
    off the reference manifold entirely (here: the scenario's OOD dataset);
  * **poor fidelity** -- the remaining ``1 - alpha`` are the right kind of
    image but degraded (here: an elastic warp of mean displacement ``delta``%
    of image width, which keeps a church a church while pushing it off the
    data manifold).

These call for opposite remedies -- reject samples vs. train longer. If a
metric's iso-contours over the ``(alpha, delta)`` grid run DIAGONALLY, the
metric is trading one failure against the other at a constant score, and its
value alone cannot tell a practitioner which they have.

For each cell we build

    Pg = (1 - alpha) . Warp(inliers, delta)  +  alpha . anomalies

with ``|Pg| = N`` fixed, and score it against ONE fixed reference set Pr of the
same size in all three feature spaces.

DESIGN
  * Pr and the inlier pool are DISJOINT draws of the same source, both size N.
    Scoring a cloud against a disjoint sample of its own distribution is what
    makes (0, 0) a true floor rather than a degenerate self-comparison.
  * Both axes are NESTED, so a step along either changes one thing only. The
    pools are pre-shuffled and consumed as PREFIXES, so the anomaly sets grow by
    inclusion as alpha rises; and the warp is drawn from a single fixed seed for
    every delta, so the displacement field is one common realisation whose
    AMPLITUDE the delta axis scales. Both choices cancel sampling variance out of
    the difference between adjacent cells, which is what the contours are drawn
    from.
  * |Pg| is held at exactly N for every cell, because FD is biased by sample
    size -- a grid with varying N would confound the effect with the bias.
  * Features are embedded ONCE per (backbone, delta) and then SLICED. Embedding
    is per-sample and stateless, so a slice of the features equals the features
    of the slice: an identity, not an approximation. Cost is
    |backbones| . (|delta| + 2) passes instead of |backbones| . |alpha| . |delta|.
  * Scenarios are sharded across the visible GPUs, one worker process pinned per
    GPU, pulling from a shared queue -- so 3 scenarios on 2 GPUs runs 2 then 1,
    and 4 scenarios on 2 GPUs runs 2 and 2.

Run::

    python experiments/underdetermination.py --n 10000
    python experiments/underdetermination.py --scenarios A C --n 5000 --gpus 0 1

Outputs, under ``<out>/``::

    grid_<scenario>.csv      one row per (alpha, delta) with every metric column
    levels_<scenario>.csv    the degradation axis: delta% -> s, sigma, resolution
    config.json              everything needed to reproduce the run
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tailgen.data.registry import PAIRS, get_dataset
from tailgen.degradation import default_sigma, degrade_uint8, displacement_pct, s_for_pct
from tailgen.features.extractors import get_extractor
from tailgen.features.preprocess import CANONICAL_SIZES
from tailgen.materialize import materialize
from tailgen.metrics import compute_prdc
from tailgen.metrics.frechet import ReferenceStats
from tailgen.metrics.prdc import knn_radii

BACKBONES = ("inception", "clip", "dinov2")


@torch.no_grad()
def embed(images: torch.Tensor, fe, batch_size: int, device: str) -> np.ndarray:
    """Features for a uint8 (n,3,S,S) tensor, via the backbone's tensor transform."""
    tf = fe.tensor_transform
    out = []
    for i in range(0, len(images), batch_size):
        blk = images[i : i + batch_size].to(device, torch.float32).div_(255.0)
        out.append(fe(tf(blk)).float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


def run_scenario(scenario: str, args, device: str) -> None:
    t_all = time.time()
    tag = f"[{scenario}@{device}]"
    print(f"{tag} start", flush=True)

    pair = PAIRS[scenario]
    size = CANONICAL_SIZES[scenario]
    N = args.n
    alphas = sorted(set(float(a) for a in args.alphas))
    deltas = sorted(set(float(d) for d in args.deltas))
    max_anom = int(round(max(alphas) * N))

    sigma = default_sigma(size)
    s_of = {d: s_for_pct(d, size, sigma) for d in deltas}

    # the degradation axis, written out so a mis-scaled sweep is visible up front
    lv = pd.DataFrame([{
        "scenario": scenario, "resolution": size, "sigma_px": sigma,
        "sigma_pct_of_width": 100.0 * sigma / size, "delta_pct": d, "s_in": s_of[d],
        "check_pct": displacement_pct(s_of[d], size, sigma),
    } for d in deltas])
    lv.to_csv(os.path.join(args.out, f"levels_{scenario}.csv"), index=False)
    print(f"{tag} res={size} sigma={sigma:.2f}px  deltas={deltas}  "
          f"s_in={[round(s_of[d], 2) for d in deltas]}", flush=True)

    # ---- pools: Pr and the inlier pool disjoint, from one seeded shuffle -----
    inlier_ds = get_dataset(pair.inlier, split=args.split)
    ood_ds = get_dataset(pair.ood, split=args.ood_split or args.split)
    if 2 * N > len(inlier_ds):
        raise SystemExit(f"{tag} need {2*N} inliers for two disjoint sets, "
                         f"{pair.inlier} has {len(inlier_ds)}")
    if max_anom > len(ood_ds):
        raise SystemExit(f"{tag} alpha={max(alphas)} needs {max_anom} anomalies, "
                         f"{pair.ood} has {len(ood_ds)}")

    mk = dict(canonical_size=size, canonical_mode=args.canonical_mode, seed=args.seed,
              num_workers=args.workers, verbose=False)
    ref = materialize(inlier_ds, n=N, offset=0, **mk)
    pool = materialize(inlier_ds, n=N, offset=N, **mk)
    anom = materialize(ood_ds, n=max_anom, offset=0, **mk)
    print(f"{tag} pools ref={tuple(ref.shape)} inlier={tuple(pool.shape)} "
          f"anom={tuple(anom.shape)} ({time.time()-t_all:.0f}s)", flush=True)

    # ---- embed once per (backbone, delta) -----------------------------------
    feats: dict[str, dict] = {}
    for bb in args.backbones:
        fe = get_extractor(bb, device=device)
        f_ref = embed(ref, fe, args.batch_size, device)
        f_anom = embed(anom, fe, args.batch_size, device) if max_anom else None
        f_deg = {}
        for d in deltas:
            # ONE seed for the whole delta axis, not seed + f(delta). The warp
            # field is blur(randn) * s: the noise is the direction, s = s_of[d]
            # is the amplitude. Re-seeding per level would draw an INDEPENDENT
            # direction for every row, so a step along delta would change both
            # the strength and the realisation of the deformation -- the alpha
            # axis is nested by prefix slicing precisely to avoid that, and the
            # delta axis has to match. Fixing the seed makes each image travel
            # one fixed trajectory as delta grows (common random numbers), which
            # cancels the field's variance out of the DIFFERENCE between
            # neighbouring cells -- and differences are what the iso-contours
            # are interpolated from.
            g = torch.Generator(device=device).manual_seed(args.seed)
            warped = degrade_uint8(pool, s_of[d], sigma=sigma, device=device, generator=g)
            f_deg[d] = embed(warped, fe, args.batch_size, device)
            del warped
        # Pr is fixed for the whole grid, so everything derived from it alone is
        # computed ONCE rather than per cell: its k-NN radii (an N x N distance
        # matrix that cannot have changed) and its Gaussian statistics including
        # Sigma^{1/2}, which is what makes the Frechet term cheap.
        feats[bb] = {"ref": f_ref, "anom": f_anom, "deg": f_deg,
                     "ref_radii": knn_radii(f_ref, args.k, device),
                     "ref_stats": ReferenceStats(f_ref, device=device)}
        del fe
        torch.cuda.empty_cache()
        print(f"{tag} {bb} embedded ({time.time()-t_all:.0f}s)", flush=True)

    # ---- sweep: every cell is a slice + concatenate, no backbone ------------
    csv_path = os.path.join(args.out, f"grid_{scenario}.csv")
    rows = []
    cells = list(itertools.product(deltas, alphas))
    for i, (d, a) in enumerate(cells, 1):
        n_anom = int(round(a * N))
        n_in = N - n_anom
        row = {"scenario": scenario, "alpha": a, "delta_pct": d, "s_in": s_of[d],
               "n_inliers": n_in, "n_anomalies": n_anom, "n_total": N}
        for bb in args.backbones:
            f = feats[bb]
            parts = [f["deg"][d][:n_in]]
            if n_anom:
                parts.append(f["anom"][:n_anom])
            fake = np.concatenate(parts, 0)
            row[f"{bb}_fd"] = f["ref_stats"].frechet_distance(fake)
            prdc = compute_prdc(f["ref"], fake, nearest_k=args.k, device=device,
                                real_radii=f["ref_radii"])
            for k, v in prdc.items():
                row[f"{bb}_{k}"] = v
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)  # survive interruption
        print(f"{tag} [{i}/{len(cells)}] alpha={a:.3g} delta={d:.3g}% "
              f"fd_dino={row.get('dinov2_fd', float('nan')):.2f} "
              f"({time.time()-t_all:.0f}s)", flush=True)

    print(f"{tag} done in {(time.time()-t_all)/60:.1f} min -> {csv_path}", flush=True)


def _worker(q, args, device):
    while True:
        try:
            sc = q.get_nowait()
        except Exception:
            return
        try:
            run_scenario(sc, args, device)
        except Exception:
            print(f"[{sc}@{device}] FAILED", flush=True)
            traceback.print_exc()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenarios", nargs="+", default=["A", "B", "C"])
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--n", type=int, default=10000, help="Size of Pr and of every Pg.")
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.0, 0.01, 0.02, 0.05, 0.10, 0.20])
    p.add_argument("--deltas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 6.0, 8.0],
                   help="Degradation axis as MEAN WARP DISPLACEMENT, %% of image width. "
                        "Resolution-independent: the same grid means the same deformation "
                        "at 32x32 and 256x256. The range tops out at 8%% because that is "
                        "where the warp stops preserving content: at 16%% a CelebA face is "
                        "no longer a face, so such a cell measures contamination rather "
                        "than fidelity loss and breaks the experiment's premise. Check "
                        "figures/<scenario>_degradation.png before raising it.")
    p.add_argument("--k", type=int, default=5, help="k-NN neighbourhood for PRDC.")
    p.add_argument("--split", default="train")
    p.add_argument("--ood_split", default=None)
    p.add_argument("--canonical_mode", default="crop", choices=["crop", "stretch"])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="GPU indices to shard scenarios over. Default: all visible.")
    p.add_argument("--out", default="./output/underdetermination")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gpus = args.gpus if args.gpus is not None else list(range(max(1, torch.cuda.device_count())))
    devices = [f"cuda:{i}" for i in gpus] if torch.cuda.is_available() else ["cpu"]
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({**vars(args), "devices": devices}, fh, indent=2)

    print(f"scenarios={args.scenarios} over {devices} "
          f"| n={args.n} | {len(args.alphas)}x{len(args.deltas)} cells each", flush=True)

    if len(devices) == 1:
        for sc in args.scenarios:
            run_scenario(sc, args, devices[0])
        return

    # Cap BLAS threads per worker BEFORE spawning: OpenBLAS here reports
    # MAX_THREADS=64 on a 32-core box, so two workers each grab every core and
    # thrash. Measured effect: 3 Frechet distances at d=2048 take 12.8 s in one
    # process and over 20x that with two running concurrently. spawn children
    # inherit this environment and read it when they import numpy.
    n_threads = max(1, (os.cpu_count() or 8) // len(devices))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n_threads)
    print(f"capping BLAS threads at {n_threads} per worker ({os.cpu_count()} cores / "
          f"{len(devices)} workers)", flush=True)
    torch.set_num_threads(n_threads)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for sc in args.scenarios:
        q.put(sc)
    procs = [ctx.Process(target=_worker, args=(q, args, d)) for d in devices]

    def _shutdown(signum, _frame):
        # spawn children do NOT die with the parent: without this, Ctrl-C in tmux
        # leaves one process per GPU holding several GB of device memory.
        print(f"\nsignal {signum} -- terminating {len(procs)} worker(s)", flush=True)
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        for pr in procs:
            pr.join(timeout=10)
        for pr in procs:
            if pr.is_alive():
                pr.kill()
        sys.exit(130)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    codes = [pr.exitcode for pr in procs]
    print(f"workers exited {codes}", flush=True)
    if any(c != 0 for c in codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
