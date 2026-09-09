"""Stage 0 (per scenario, once): fit a feature extractor on the reference set.

WHY A DOMAIN-TRAINED EXTRACTOR AT ALL

The 2x2 separates dilution (a property of the STATISTIC) from unreadability (a
property of the EXTRACTOR). ``ad_separability.py`` says the attribute scenarios
are unreadable in every pretrained space: a bald man is not unusual to a model
trained on the internet, and the iso-contours on those rows are flat under mean
and tail aggregation alike. That is not a claim that the anomaly is invisible --
it is a claim about the extractor. Baldness is anomalous only RELATIVE TO A POOL
OF MEN WITH HAIR, and the only model that has that pool as its notion of normal
is one fitted on it.

So: one autoencoder per scenario, trained on that scenario's reference set and
nothing else, with its bottleneck as the feature. The reference set IS the
domain. If the in-support anomalies become detectable here while ``ood-faces``
stays vertical, the flatness was the extractor's and not the metric's.

WHAT IT MAY NOT SEE

Not one image from the anomaly pool, and not one from the inlier pool the
degraded samples are drawn from. Both would leak: the first turns an
unsupervised extractor into a supervised one, the second lets the encoder learn
the exact images whose warps it will later be asked to score. The reference set
is the first ``n`` entries of the SAME seeded permutation ``materialize`` deals
out to ``cache_features.py``, and the inlier pool is the next ``n`` -- disjoint by
construction, and identical here to what is embedded there because it is the
same call with the same seed.

HOW LONG TO TRAIN, AND WHAT SELECTS IT. Two modes, and the choice is recorded.

  --val-frac 0, --early-stop-patience 0 (the original spec). Fitted on all n
  reference images, fixed epoch count, cosine schedule to completion, no
  checkpoint chosen -- nothing selects on a held-out number, so none is
  withheld. This is what the first `dae` run did, and it is WRONG for this
  architecture at these epoch counts: reconstruction MSE on the generalisation
  slice bottoms out around epoch 40--70 and then climbs 15--25% while the train
  MSE keeps falling, so the shipped weights are the worst-generalising point on
  the curve rather than the best one, and every downstream number is measured on
  a memorised encoder.

  --val-frac f > 0 with --early-stop-patience p (the `dae-es` recipe). A
  fraction f of the reference set is held back from the OPTIMISER, the encoder
  is evaluated on it every epoch, training stops after p epochs without an
  improvement, and the ARGMIN-val weights are the ones written. Selection is on
  the REFERENCE slice and never on the inlier pool -- that pool is what the
  experiment scores on, and tuning against it is a subtler leak than the one
  training on all n avoids. The --gen-check MSE is still reported every epoch,
  still on the inlier pool, and is still never selected on: it is the honest
  read-out, and keeping it out of the criterion is what makes it one.

  One caveat, stated rather than hidden. The cosine schedule is laid out over
  the FULL --epochs budget, so a run that stops at epoch 80 of 200 never reaches
  the annealed low-LR regime. The weights written are still the best the run
  ever reached by the only criterion allowed to select, but if the stop lands
  very early the honest follow-up is to re-run with --epochs set to the stopping
  epoch, so the schedule completes over the budget actually used.

NO AUGMENTATION. None, deliberately, and especially nothing geometric. The delta
axis is an elastic warp; an encoder trained with random flips, crops or warps is
an encoder trained to be INVARIANT to the deformation the experiment measures.
The transform is exactly ``domain_tensor_transform`` -- the same object
``embed()`` will apply -- so training and extraction see one pipeline, not two
implementations of one intention.

Run::

    python experiments/train_domain_encoder.py --scenario attribute-bald
    ./scripts/train_domain_encoders.sh                 # all five, both GPUs

Outputs::

    checkpoints/<tag>/<scenario>.pt      weights + arch + recipe + weight sha
    checkpoints/<tag>/<scenario>.json    the same minus the tensors, readable
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tailgen.data.registry import PAIRS, get_dataset, list_pairs
from tailgen.features.domain import DEFAULT_CKPT_ROOT, DOMAIN_BACKBONES, build_arch, ckpt_path
from tailgen.features.domain import checkpoint as ckpt_io
from tailgen.features.preprocess import (
    CANONICAL_SIZES,
    DOMAIN_MEAN,
    DOMAIN_RESOLUTION,
    DOMAIN_STD,
    canonical_mode_for,
    domain_tensor_transform,
)
from tailgen.materialize import materialize


def pool_sha(x: torch.Tensor) -> str:
    """Content hash of the materialised training pool.

    The pool is a deterministic function of (dataset, split, n, offset, seed,
    canonical size/mode), but that is six fields agreeing rather than the images
    agreeing. Hashing the uint8 tensor itself makes "trained on the same data"
    checkable in one comparison, which is what a reader of the meta wants.
    """
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="attribute-bald", choices=list_pairs())
    p.add_argument("--tag", default="dae", choices=sorted(DOMAIN_BACKBONES),
                   help="Which registered pretraining procedure this run produces a "
                        "checkpoint for. It becomes the BACKBONE NAME in the cache "
                        "filename, so a second procedure gets its own caches and its "
                        "own columns instead of overwriting these.")
    p.add_argument("--arch", default="conv_ae", help="Registered architecture.")
    p.add_argument("--latent", type=int, default=256,
                   help="Bottleneck width = the feature dimension. In the same range "
                        "as the pretrained backbones (512 CLIP, 1024 DINOv2, 2048 "
                        "Inception) so the k-NN geometry downstream is comparable.")
    p.add_argument("--base", type=int, default=32, help="Channels in the first stage.")
    p.add_argument("--depth", type=int, default=5, help="Stride-2 stages.")
    p.add_argument("--resolution", type=int, default=DOMAIN_RESOLUTION,
                   help="Input resolution of the encoder. ONE value for every "
                        "scenario -- see preprocess.domain_transform.")
    p.add_argument("--n", type=int, default=9500,
                   help="Size of the reference set. Must match the cache's --n, or the "
                        "encoder was fitted on a different pool than the one embedded.")
    p.add_argument("--holdout", type=int, default=0,
                   help="Reference images NOT trained on, taken from the END of the "
                        "reference set. 0 = train on all of it, which is the spec. Use "
                        "it if the (alpha=0, delta=0) calibration check fires: those "
                        "queries are the training images, and an encoder that has "
                        "memorised them puts them closer together than any held-out "
                        "draw. The held-out rows stay in the cache either way -- this "
                        "only decides what the OPTIMISER saw.")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--gen-check", type=int, default=1000,
                   help="Images from the INLIER POOL used to print a generalisation "
                        "reconstruction MSE. Never trained on, never selected on, and "
                        "costing no training data: the inlier pool is offset n of the "
                        "same seeded permutation, so it is disjoint from the reference "
                        "set by construction and is already the pool deg_<delta> is "
                        "built from. 0 disables it.")
    p.add_argument("--val-frac", type=float, default=0.0,
                   help="Fraction of the reference set held back from the OPTIMISER "
                        "for an in-ref loss curve. Default 0 -- the encoder is fitted "
                        "on all n reference images, which is the spec, and the "
                        "generalisation signal comes from --gen-check instead at no "
                        "cost in training data. Raise it only if something starts "
                        "SELECTING on a validation number (tuning --latent, --depth, "
                        "--epochs): measuring that on the inlier pool would tune "
                        "against the very pool the experiment scores on, which is a "
                        "subtler leak than the one it avoids. If the calibration also "
                        "needs a held-out slice, use --holdout for both rather than "
                        "carving two disjoint sets out of one reference set.")
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help="Stop after this many epochs with no improvement in the "
                        "VALIDATION mse, and write the best-val weights rather than "
                        "the last ones. 0 = off, the fixed-budget spec. Requires "
                        "--val-frac > 0: the criterion has to be a reference-set "
                        "slice, because the only other held-out pool here is the "
                        "inlier pool the experiment scores on. The epoch budget "
                        "--epochs and its cosine schedule are unchanged -- this "
                        "chooses a point on that run, it does not reshape it.")
    p.add_argument("--eval-every", type=int, default=10,
                   help="Epoch cadence for the printed curve. When a validation "
                        "slice exists it is evaluated EVERY epoch regardless, since "
                        "that is what early stopping reads.")
    p.add_argument("--split", default="train")
    p.add_argument("--canonical_mode", default=None, choices=["crop", "stretch"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0,
                   help="Same seed as the cache: it selects the reference set.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ckpt-dir", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--force", action="store_true",
                   help="Retrain even if a checkpoint is already there.")
    args = p.parse_args()

    if args.early_stop_patience and args.val_frac <= 0:
        raise SystemExit(
            "--early-stop-patience needs --val-frac > 0. Early stopping SELECTS a "
            "checkpoint, and the only pool it may select on is a slice of the "
            "reference set; the inlier pool --gen-check reads is what the "
            "experiment scores on, so stopping on it would tune against the "
            "measurement. Try --val-frac 0.05 --early-stop-patience 20.")

    device = args.device if torch.cuda.is_available() else "cpu"
    out = ckpt_path(args.tag, args.scenario, args.ckpt_dir)
    tag = f"[train {args.tag}/{args.scenario}@{device}]"
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{tag} {out} exists; pass --force to retrain. (Retraining "
                         f"changes the weight sha, so caches built from the old one "
                         f"will be refused rather than silently mixed.)")

    size = CANONICAL_SIZES[args.scenario]
    cmode = canonical_mode_for(args.scenario, args.canonical_mode)
    t0 = time.time()

    # ---- the reference set, byte for byte the one cache_features.py embeds ----
    pair = PAIRS[args.scenario]
    inlier_ds = get_dataset(pair.inlier, split=args.split)
    if 2 * args.n > len(inlier_ds):
        raise SystemExit(f"{tag} need {2*args.n} inliers for two disjoint sets, "
                         f"{pair.inlier} has {len(inlier_ds)}")
    ref = materialize(inlier_ds, n=args.n, offset=0, canonical_size=size,
                      canonical_mode=cmode, seed=args.seed,
                      num_workers=args.workers, verbose=False)
    sha_pool = pool_sha(ref)
    n_fit = args.n - args.holdout
    if n_fit <= 0:
        raise SystemExit(f"{tag} --holdout {args.holdout} leaves nothing to train on")
    # The holdout comes off the END, so ref[:n_fit] is a prefix -- the same
    # nesting-by-prefix convention the anomaly and degradation pools use, which
    # means a downstream script can name the trained-on rows without a mask.
    fit = ref[:n_fit]
    print(f"{tag} reference {tuple(ref.shape)} at {size}/{cmode}, "
          f"fitting on {n_fit} (holdout {args.holdout}), sha={sha_pool[:12]} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # The generalisation slice. offset=args.n is the INLIER POOL -- the next n
    # entries of the same permutation the reference set is the first n of -- so
    # it is disjoint from everything the optimiser sees without any of the
    # reference set being withheld. It is also the pool deg_<delta> is built
    # from, which makes this MSE the reconstruction error on exactly the images
    # the (alpha=0, delta=0) cell is assembled out of.
    gen = None
    n_gen = min(args.gen_check, len(inlier_ds) - args.n)
    if n_gen > 0:
        gen = materialize(inlier_ds, n=n_gen, offset=args.n, canonical_size=size,
                          canonical_mode=cmode, seed=args.seed,
                          num_workers=args.workers, verbose=False)
        print(f"{tag} generalisation slice {tuple(gen.shape)} from the inlier pool "
              f"(offset {args.n}) ({time.time()-t0:.0f}s)", flush=True)

    # ---- model, data, optimiser ------------------------------------------
    torch.manual_seed(args.seed)
    net = build_arch(args.arch, latent_dim=args.latent, base=args.base,
                     depth=args.depth, resolution=args.resolution).to(device)
    tf = domain_tensor_transform(args.resolution)

    g = np.random.default_rng(args.seed + 1)
    perm = g.permutation(n_fit)
    n_val = int(round(args.val_frac * n_fit))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * max(1, len(tr_idx) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    def batches(idx, bs, shuffle, rng=None, src=None):
        src = fit if src is None else src
        order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
        for i in range(0, len(order) - (bs - 1 if shuffle else 0), bs):
            sel = torch.as_tensor(idx[order[i:i + bs]], dtype=torch.long)
            # uint8 -> [0,1] -> the extractor's own transform: the exact path
            # tailgen.features.embed takes, so the encoder is trained on the
            # tensors it will later be asked to encode.
            yield tf(src[sel].to(device, torch.float32).div_(255.0))

    @torch.no_grad()
    def evaluate(idx, src=None) -> float:
        if idx is None or not len(idx):
            return float("nan")
        net.eval()
        tot = n = 0.0
        for x in batches(idx, args.batch_size, shuffle=False, src=src):
            tot += torch.nn.functional.mse_loss(net(x), x, reduction="sum").item()
            n += x.numel()
        net.train()
        return tot / max(n, 1)

    gen_idx = np.arange(len(gen)) if gen is not None else None

    print(f"{tag} {args.arch} d={args.latent} at {args.resolution}px, "
          f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M params, "
          f"{len(tr_idx)} train / {len(val_idx)} val / {n_gen} gen, "
          f"{steps} steps", flush=True)

    rng = np.random.default_rng(args.seed + 2)
    curve = []
    # A validation slice is evaluated every epoch, because that is the cadence
    # early stopping reads; without one the cadence is only the printed curve's.
    track_val = len(val_idx) > 0
    best = {"epoch": 0, "val_mse": float("inf"), "gen_mse": float("nan"),
            "train_mse": float("nan")}
    best_state = None
    stopped_early = False
    net.train()
    for ep in range(1, args.epochs + 1):
        tot = n = 0.0
        for x in batches(tr_idx, args.batch_size, shuffle=True, rng=rng):
            loss = torch.nn.functional.mse_loss(net(x), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        report = ep % max(1, args.eval_every) == 0 or ep == 1 or ep == args.epochs
        if track_val or report:
            va, ge = evaluate(val_idx), evaluate(gen_idx, src=gen)
            row = {"epoch": ep, "train_mse": tot / n, "val_mse": va, "gen_mse": ge}
            curve.append(row)
            # The snapshot lives on the CPU: a second copy of a 6M-parameter
            # encoder is 25 MB there and would be 25 MB of the device's budget
            # otherwise, for no reason -- it is only read once, at the end.
            if track_val and va < best["val_mse"]:
                best = dict(row)
                best_state = {k: v.detach().to("cpu", copy=True)
                              for k, v in net.state_dict().items()}
        if report:
            extra = (f"  val {va:.5f}  best {best['val_mse']:.5f}@{best['epoch']}"
                     if track_val else "")
            print(f"{tag} epoch {ep:3d}/{args.epochs}  train {tot/n:.5f}  "
                  f"gen {ge:.5f}  gap {ge/(tot/n):.2f}x{extra}  "
                  f"lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)",
                  flush=True)
        if args.early_stop_patience and ep - best["epoch"] >= args.early_stop_patience:
            stopped_early = True
            print(f"{tag} EARLY STOP at epoch {ep}: {args.early_stop_patience} "
                  f"epochs without a val improvement on {best['val_mse']:.5f} "
                  f"@ epoch {best['epoch']}", flush=True)
            break

    # What gets written is the best-val point, not the last one. With no
    # validation slice there is nothing to select on and the last point is the
    # only point, which is the original spec unchanged.
    epochs_run = curve[-1]["epoch"] if curve else 0
    if best_state is not None:
        net.load_state_dict(best_state)
        print(f"{tag} restored epoch {best['epoch']}: val {best['val_mse']:.5f}  "
              f"gen {best['gen_mse']:.5f}  train {best['train_mse']:.5f}  "
              f"(last epoch {epochs_run} was gen {curve[-1]['gen_mse']:.5f}, "
              f"{100*(curve[-1]['gen_mse']/best['gen_mse'] - 1):+.1f}%)", flush=True)
    selection = {
        "criterion": "val_mse (reference-set slice)" if track_val else None,
        "early_stop_patience": args.early_stop_patience,
        "epochs_budget": args.epochs, "epochs_run": epochs_run,
        "stopped_early": stopped_early,
        "selected_epoch": best["epoch"] if best_state is not None else epochs_run,
        "best": dict(best) if best_state is not None else None,
        "last": curve[-1] if curve else None,
        # Stated because it is a real limitation of selecting a point on a fixed
        # schedule: a run stopped at 80 of 200 never annealed. See the docstring.
        "schedule_completed": (not stopped_early),
    }

    # ---- write, with the identity that makes two runs distinguishable ----
    sha = ckpt_io.save(
        out, arch=args.arch,
        arch_kwargs=dict(latent_dim=args.latent, base=args.base, depth=args.depth,
                         resolution=args.resolution),
        state_dict=net.state_dict(),
        preprocess={"resolution": args.resolution, "mean": list(DOMAIN_MEAN),
                    "std": list(DOMAIN_STD), "interpolation": "bicubic",
                    "antialias": True, "clamp": [0.0, 1.0],
                    "transform": str(domain_tensor_transform(args.resolution))},
        training={"objective": "mse-reconstruction", "epochs": args.epochs,
                  "batch_size": args.batch_size, "lr": args.lr,
                  "weight_decay": args.weight_decay, "optimizer": "adamw",
                  "schedule": "cosine", "augmentation": None,
                  "n_fit": n_fit, "n_train": len(tr_idx), "n_val": len(val_idx),
                  "n_gen": int(n_gen), "gen_pool": "inlier (offset n)",
                  "val_frac": args.val_frac, "selection": selection,
                  "final": (dict(best) if best_state is not None
                            else (curve[-1] if curve else None)),
                  "curve": curve,
                  "seed": args.seed, "git": git_rev(),
                  "torch": torch.__version__},
        data={"scenario": args.scenario, "pool": "ref", "dataset": pair.inlier,
              "split": args.split, "n": args.n, "offset": 0, "holdout": args.holdout,
              "seed": args.seed, "canonical_size": size, "canonical_mode": cmode,
              "pool_sha256": sha_pool},
    )
    print(f"{tag} done in {(time.time()-t0)/60:.1f} min -> {out}\n"
          f"{tag} identity {args.tag}/{args.arch}/d{args.latent}@{sha[:12]}\n"
          f"{tag} next:  python experiments/cache_features.py --scenario "
          f"{args.scenario} --backbone {args.tag} --n {args.n} --max-alpha 0.2",
          flush=True)


if __name__ == "__main__":
    main()
