"""Gap ceiling G and drift ceiling D per scenario, backbone and degradation level.

Both are total variation distances between two pools of cached features:

    G(delta) = TV(hallucinations, inliers at delta)
    D(delta) = TV(inliers at delta + h, inliers at delta) / h,  h = 0.5

TV is a supremum over regions, estimated from the features alone. Each pool is
capped at --pool rows, shuffled, and cut into two equal parts. A logistic
regression is fitted on the first parts; each threshold on its output defines a
region (a half-space, either side). On the second parts the estimate is the
largest difference between the fraction of one pool inside a region and the
fraction of the other, maximised over thresholds -- the two-sample KS statistic
of the fitted score. Reported as the mean over --splits random splits, with
their spread as the sd. Only regions a linear classifier can draw are searched,
so every value is a lower bound on the true TV.

Nothing outside the two pools being compared enters the estimate: no reference
set, and by default no normalisation or standardisation, so a cell depends only
on the two sets of features it compares.

For D the two levels are drawn from DISJOINT halves of the inlier pool. The
cache holds every level of the same images, so comparing the same rows at two
warp strengths lets the classifier separate them by image identity instead of by
the distributions; --paired-d does that and is kept only for reproducing the
2026-09-20 file.

The null column is the same estimator applied to two disjoint pools drawn from
the SAME inliers, where the true TV is zero. It is the floor this protocol
reports on identical distributions, and it grows as the held-out halves shrink,
so a G or D near it is not distinguishable from no separation at all.

D is undefined at the top level, where there is no delta + h, and is bounded
above by 1/h because a TV is at most 1.

    ./scripts/05_ceilings.sh                 # the stage: the sweep, then the summary
    python tailgen/experiments/ceilings.py --backbones clip
    python tailgen/experiments/ceilings.py --check <an earlier ceilings.csv>
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.degradation import get_family, list_families

DEFAULT_OUT = os.path.join(REPO, "output", "05_ceilings", "elastic")
SCENARIOS = ["ood-faces", "ood-scenes", "attribute-bald", "attribute-glasses", "count-shapes"]
BACKBONES = ["inception", "clip", "dinov2"]


def load_cache(cache_dir: str, scenario: str, backbone: str, n: int, seed: int,
               degradation: str = "elastic"):
    """The npz written by tailgen/experiments/cache_features.py, as a dict of arrays.

    Same stem rule as cache_features.cache_paths: the elastic family keeps the
    original name so the paper's caches are still found.
    """
    fam = "" if degradation == "elastic" else f"_{degradation}"
    stem = os.path.join(cache_dir, f"{scenario}_{backbone}{fam}_n{n}_seed{seed}")
    if not os.path.exists(stem + ".npz"):
        raise SystemExit(f"no cache at {stem}.npz\nBuild it first:  ./scripts/01_caches.sh")
    with np.load(stem + ".npz") as z:
        return {k: z[k] for k in z.files}


def largest_mass_difference(sa, sb) -> float:
    """Largest |mass difference| a one-sided threshold on the score achieves.

    Sorted rather than compared pairwise: the same number as scanning every
    threshold against every sample, at O(n log n) instead of O(n^2). Ties are
    evaluated once per distinct value, so a repeated score cannot be split by a
    threshold that falls inside it.
    """
    s = np.concatenate([sa, sb])
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    is_a = np.concatenate([np.ones(len(sa), bool), np.zeros(len(sb), bool)])[order]
    ca = np.cumsum(is_a) / len(sa)
    cb = np.cumsum(~is_a) / len(sb)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    return float(np.abs(ca[last] - cb[last]).max())


def transform(fit_rows, mode: str, ref=None):
    """The map applied to both pools. 'none' by default: the raw cached features."""
    if mode == "none":
        return lambda A: A
    base = ref if mode == "ref" else fit_rows
    sc = StandardScaler().fit(base)
    return lambda A: sc.transform(A)


def tv(A, B, splits: int, C: float, prep: str, ref=None,
       fit_frac: float = 0.5, seed0: int = 0) -> tuple[float, float]:
    """Mean and sd of the TV estimate over ``splits`` independent splits."""
    vals = []
    for s in range(seed0, seed0 + splits):
        rng = np.random.RandomState(s)
        a, b = A[rng.permutation(len(A))], B[rng.permutation(len(B))]
        ha, hb = int(round(len(a) * fit_frac)), int(round(len(b) * fit_frac))
        tf = transform(np.r_[a[:ha], b[:hb]], prep, ref)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=C).fit(
            np.r_[tf(a[:ha]), tf(b[:hb])], np.r_[np.zeros(ha), np.ones(hb)])
        vals.append(largest_mass_difference(
            lr.decision_function(tf(a[ha:])), lr.decision_function(tf(b[hb:]))))
    return float(np.mean(vals)), float(np.std(vals))


def check(new: pd.DataFrame, path: str) -> None:
    """Print every cell of ``new`` beside a reference file, flagging the gaps."""
    old = pd.read_csv(path)
    key = ["scenario", "backbone", "delta_pct"]
    m = new.merge(old, on=key, suffixes=("", "_ref"))
    if m.empty:
        raise SystemExit(f"no rows in common with {path}")
    flagged = 0
    print(f"\ncheck against {path}")
    print(f"{'scenario':17s} {'backbone':10s} {'delta':>5s} "
          f"{'G':>7s} {'G_ref':>7s} {'dG':>8s}  {'D':>7s} {'D_ref':>7s} {'dD':>8s}")
    for _, r in m.iterrows():
        marks = ""
        for q in ("G", "D"):
            d, sd = r[q] - r[f"{q}_ref"], r[f"{q}_sd_ref"]
            if np.isfinite(d) and np.isfinite(sd) and abs(d) > max(sd, 1e-12):
                marks += q
        flagged += bool(marks)
        print(f"{r.scenario:17s} {r.backbone:10s} {r.delta_pct:5.1f} "
              f"{r.G:7.4f} {r.G_ref:7.4f} {r.G - r.G_ref:+8.4f}  "
              f"{r.D:7.4f} {r.D_ref:7.4f} {r.D - r.D_ref:+8.4f}  {marks}")
    print(f"\n{flagged}/{len(m)} rows differ from the reference by more than its sd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--backbones", nargs="+", default=BACKBONES, choices=BACKBONES)
    ap.add_argument("--n", type=int, default=9500, help="Must match the cache.")
    ap.add_argument("--seed", type=int, default=0, help="Must match the cache.")
    ap.add_argument("--pool", type=int, default=1900,
                    help="Rows taken from each pool before splitting, 0 for all of "
                         "them. The held-out half is what the max over thresholds is "
                         "measured on, so a small pool raises the null floor. D needs "
                         "2x this many inlier rows, since its two levels use disjoint images.")
    ap.add_argument("--fit-frac", type=float, default=0.5,
                    help="Fraction of each pool used to fit. 0.5 is the equal split "
                         "the paper describes.")
    ap.add_argument("--prep", choices=["none", "fit", "ref"], default="none",
                    help="Feature map: none (raw), fit (standardise on the fit halves), "
                         "ref (standardise on the reference set). The estimate is "
                         "self-contained only for none and fit.")
    ap.add_argument("--splits", type=int, default=3, help="Random splits averaged over.")
    ap.add_argument("--degradation", default="elastic", choices=list_families(),
                    help="Which degradation family's cache to read.")
    ap.add_argument("--h", type=float, default=None,
                    help="Secant step for D, in the family's delta units. Default: "
                         "that family's level spacing, which is the only step the "
                         "cache can supply -- D compares two CACHED levels.")
    ap.add_argument("--C", type=float, default=1.0, help="Logistic regression inverse penalty.")
    ap.add_argument("--paired-d", action="store_true",
                    help="Compare the two levels on the SAME images, as the 2026-09-20 "
                         "run did. Kept only to reproduce that file: it lets the "
                         "classifier use image identity and the estimate then depends "
                         "on the pool size rather than on the distributions.")
    ap.add_argument("--no-null", action="store_true",
                    help="Skip the same-distribution null column.")
    ap.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--csv-name", default="ceilings.csv",
                    help="The stage's own artifact. 05_ceilings.sh skips rather than "
                         "overwriting an existing one; FORCE=1 replaces it.")
    ap.add_argument("--check", default=None, metavar="CSV",
                    help="Compare the result cell by cell with an existing CSV.")
    args = ap.parse_args()

    fam = get_family(args.degradation)
    if args.h is None:
        args.h = fam.step
    os.makedirs(args.out, exist_ok=True)
    rows, t0 = [], time.time()
    cap = args.pool or None

    for backbone in args.backbones:
        for sc in args.scenarios:
            feats = load_cache(args.cache_dir, sc, backbone, args.n, args.seed,
                               args.degradation)
            ref = feats["ref"] if args.prep == "ref" else None
            pos = feats["anom"][:cap]
            deltas = sorted(float(k[4:]) for k in feats if k.startswith("deg_"))

            for delta in deltas:
                deg = feats[f"deg_{delta:g}"]
                inl = deg[:cap]
                g, g_sd = tv(pos, inl, args.splits, args.C, args.prep, ref, args.fit_frac)

                # The two levels are compared on DISJOINT images. The cache holds
                # every level of the same inlier pool, so slicing both at [:cap]
                # would put one photograph in both classes at two warp strengths;
                # a linear classifier in 2048 dimensions then learns per-image
                # directions that reappear in the held-out half, and the estimate
                # stops being a statement about the two distributions. Measured on
                # faces/inception at delta 2: 0.91 paired at cap=500 against 0.24
                # disjoint, converging only as the pool approaches the whole set.
                nxt = f"deg_{delta + args.h:g}"
                if nxt not in feats:
                    d = d_sd = float("nan")
                elif args.paired_d:
                    d, d_sd = tv(feats[nxt][:cap], inl, args.splits, args.C,
                                 args.prep, ref, args.fit_frac)
                    d, d_sd = d / args.h, d_sd / args.h
                elif cap is None or len(deg) < 2 * cap:
                    raise SystemExit(
                        f"--pool {args.pool} needs {2 * (cap or len(deg))} inlier rows "
                        f"for disjoint level pools, cache has {len(deg)}")
                else:
                    d, d_sd = tv(feats[nxt][:cap], deg[cap:2 * cap], args.splits,
                                 args.C, args.prep, ref, args.fit_frac)
                    d, d_sd = d / args.h, d_sd / args.h

                # Two disjoint draws from the same inliers: a true TV of zero.
                if args.no_null or cap is None or len(deg) < 2 * cap:
                    null = null_sd = float("nan")
                else:
                    null, null_sd = tv(deg[cap:2 * cap], inl, args.splits, args.C,
                                       args.prep, ref, args.fit_frac)

                rows.append({"scenario": sc, "backbone": backbone,
                             "degradation": fam.name, "delta_pct": delta,
                             "G": g, "G_sd": g_sd, "D": d, "D_sd": d_sd,
                             "null": null, "null_sd": null_sd})
            print(f"[{backbone}/{sc}/{fam.name}] {len(deltas)} levels, {len(pos)} vs {len(inl)} "
                  f"per pool, {args.splits} splits, prep={args.prep} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    dst = os.path.join(args.out, args.csv_name)
    df.to_csv(dst, index=False)
    print(f"-> {dst}  ({len(df)} rows)")
    if not args.no_null:
        print(f"null floor (same distribution): median {df['null'].median():.4f}, "
              f"max {df['null'].max():.4f}")
    if args.check:
        check(df, args.check)


if __name__ == "__main__":
    main()
