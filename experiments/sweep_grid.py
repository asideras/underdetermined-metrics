"""Stage 2 (fast, run often): score the (alpha, delta) grid from cached features.

No dataset, no backbone, no GPU-hours -- ``cache_features.py`` already paid for
those. Every cell here is a slice of two cached matrices, a concatenate, and a
call to each function in the ``tailgen/metrics/registry.py`` registry:

    Pg(alpha, delta) = deg_<delta>[: n - round(alpha*n)]  ++  anom[: round(alpha*n)]

which is exactly the set the real sweep builds, because embedding is per-sample
and stateless.

Run::

    python experiments/sweep_grid.py                                   # the default grid
    python experiments/sweep_grid.py --metrics fd prdc mymetric        # with a new method
    python experiments/sweep_grid.py --alphas 0 0.05 0.1 --deltas 0 2  # a smoke test

Outputs, under ``--out``::

    grid_<scenario>.csv    one row per cell, same schema as the real run
    levels_<scenario>.csv  the degradation axis, copied out of the cache meta
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from tailgen.data.registry import list_pairs
from tailgen.features.extractors import list_extractors

from cache_features import DEFAULT_DELTAS, cache_paths, dkey
from tailgen.metrics.registry import METRICS, PARAMS, Ctx, ReferenceStats, knn_radii

DEFAULT_ALPHAS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]


def load_cache(cache_dir: str, scenario: str, backbone: str, n: int, seed: int):
    npz_path, meta_path = cache_paths(cache_dir, scenario, backbone, n, seed)
    if not os.path.exists(npz_path):
        raise SystemExit(
            f"no feature cache at {npz_path}.\nBuild it first:\n"
            f"  python experiments/cache_features.py --scenario {scenario} "
            f"--backbone {backbone} --n {n} --seed {seed}"
        )
    with np.load(npz_path) as z:
        feats = {k: z[k] for k in z.files}
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return feats, meta, npz_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="ood-scenes", choices=list_pairs())
    p.add_argument("--backbone", default="clip", choices=list_extractors(),
                   help="Any registered extractor, including a domain-trained one -- "
                        "this stage only reads the cache that backbone wrote.")
    p.add_argument("--n", type=int, default=10000, help="Must match the cache.")
    p.add_argument("--seed", type=int, default=0, help="Must match the cache.")
    p.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    p.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS,
                   help="Must be a subset of the cached levels -- degradation is a "
                        "pixel-space operation and cannot be synthesised here.")
    p.add_argument("--k", type=int, default=5, help="k-NN neighbourhood for PRDC.")
    p.add_argument("--metrics", nargs="+", default=None,
                   help=f"Registry entries to run. Default: all "
                        f"({' '.join(sorted(METRICS))} as registered at import).")
    p.add_argument("--score-k", type=int, default=50,
                   help="k for the candidate method's k-NN score. NOT --k: 5 is PRDC's "
                        "manifold default and is far too coarse for a neighbourhood "
                        "FRACTION -- it admits only 6 distinct values and puts the null "
                        "tail at 0.86, leaving 0.14 of headroom. Measured at delta=0 on "
                        "ood-faces/CLIP, the alpha=0 -> 0.1 range is 0.15 at k=5 and "
                        "0.38 at k=50.")
    p.add_argument("--score-r", type=int, default=20,
                   help="Rank of the local reference subspace projected out. Must be "
                        "< --score-k. Nearly inert at these dimensions: k neighbours "
                        "span at most k-1 of D dims, so even r=k-1 removes ~37%% of the "
                        "residual energy and the score stays dominated by ||x - mu_x||.")
    p.add_argument("--score-q", type=float, default=0.1,
                   help="Tail fraction q: the aggregator is the mean of the top q of "
                        "the per-sample scores.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    p.add_argument("--out", default=os.path.join(REPO, "output", "underdetermination"))
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    tag = f"[sweep {args.scenario}/{args.backbone}@{device}]"

    feats, meta, npz_path = load_cache(args.cache_dir, args.scenario, args.backbone,
                                       args.n, args.seed)
    f_ref = feats["ref"]
    f_anom = feats["anom"] if "anom" in feats else np.zeros((0, f_ref.shape[1]),
                                                           dtype=f_ref.dtype)
    N = len(f_ref)
    if args.n != N:
        raise SystemExit(f"{tag} --n {args.n} but the cache holds {N} reference rows")

    alphas = sorted(set(float(a) for a in args.alphas))
    deltas = sorted(set(float(d) for d in args.deltas))
    max_anom = int(round(max(alphas) * N))

    missing = [d for d in deltas if dkey(d) not in feats]
    if missing:
        raise SystemExit(
            f"{tag} cache {os.path.basename(npz_path)} has no features for deltas "
            f"{missing} (cached: {meta.get('deltas', 'unknown')}).\n"
            f"The warp is a PIXEL-space operation, so a new level has to be embedded:\n"
            f"  python experiments/cache_features.py --scenario {args.scenario} "
            f"--backbone {args.backbone} --n {N} --deltas {' '.join(f'{d:g}' for d in missing)}"
        )
    if max_anom > len(f_anom):
        raise SystemExit(
            f"{tag} alpha={max(alphas)} needs {max_anom} anomaly features, cache has "
            f"{len(f_anom)}.\n"
            f"  python experiments/cache_features.py --scenario {args.scenario} "
            f"--backbone {args.backbone} --n {N} --max-alpha {max(alphas)}"
        )

    PARAMS["k"], PARAMS["r"], PARAMS["q"] = args.score_k, args.score_r, args.score_q

    metrics = args.metrics or list(METRICS)
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise SystemExit(f"{tag} unknown metric(s) {unknown}; registered: {sorted(METRICS)}")

    # the degradation axis, alongside the grid so the plot directory stands alone
    levels = [lv for lv in meta.get("levels", []) if float(lv["delta_pct"]) in deltas]
    if levels:
        pd.DataFrame([{"scenario": args.scenario, "resolution": meta.get("size"),
                       "sigma_px": meta.get("sigma_px"),
                       "sigma_pct_of_width": meta.get("sigma_pct_of_width"), **lv}
                      for lv in levels]).to_csv(
            os.path.join(args.out, f"levels_{args.scenario}.csv"), index=False)
    s_of = {float(lv["delta_pct"]): float(lv["s_in"]) for lv in levels}

    print(f"{tag} {len(alphas)}x{len(deltas)} cells, dim={f_ref.shape[1]}, "
          f"metrics={metrics}  <- {os.path.basename(npz_path)}", flush=True)

    # Pr is fixed for the whole grid, so everything derived from it alone is
    # computed ONCE: its k-NN radii and its Gaussian statistics including
    # Sigma^{1/2}, which is what makes the Frechet term cheap.
    ref_radii = knn_radii(f_ref, args.k, device)
    ref_stats = ReferenceStats(f_ref, device=device)
    scratch: dict = {}
    print(f"{tag} reference statistics ready ({time.time()-t0:.1f}s)", flush=True)

    csv_path = os.path.join(args.out, f"grid_{args.scenario}.csv")
    rows = []
    cells = list(itertools.product(deltas, alphas))
    for i, (d, a) in enumerate(cells, 1):
        n_anom = int(round(a * N))
        n_in = N - n_anom
        parts = [feats[dkey(d)][:n_in]]
        if n_anom:
            parts.append(f_anom[:n_anom])
        f_fake = np.concatenate(parts, 0)

        row = {"scenario": args.scenario, "alpha": a, "delta_pct": d,
               "s_in": s_of.get(d, float("nan")), "n_inliers": n_in,
               "n_anomalies": n_anom, "n_total": N}
        ctx = Ctx(f_ref=f_ref, f_fake=f_fake, ref_radii=ref_radii, ref_stats=ref_stats,
                  k=args.k, device=device, alpha=a, delta=d, backbone=args.backbone,
                  scratch=scratch, f_deg=feats[dkey(d)], f_anom_all=f_anom,
                  n_inliers=n_in, n_anomalies=n_anom)
        for m in metrics:
            for key, val in METRICS[m](ctx).items():
                row[f"{args.backbone}_{key}"] = val
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)  # survive interruption
        # Report the metrics this run actually computed, not a hardcoded fd that
        # prints nan whenever the sweep is scoring a candidate on its own.
        shown = " ".join(f"{c.partition('_')[2]}={row[c]:.4g}"
                         for c in row if c.startswith(f"{args.backbone}_"))
        print(f"{tag} [{i}/{len(cells)}] alpha={a:.3g} delta={d:.3g}% {shown} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print(f"{tag} done in {(time.time()-t0)/60:.1f} min -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
