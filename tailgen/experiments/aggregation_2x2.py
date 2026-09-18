"""Mean vs. tail aggregation: the same score, aggregated two ways (DINOv2).

WHAT THIS SEPARATES

A scalar metric can miss contamination for two independent reasons, and the
(alpha, delta) grid alone cannot tell them apart:

  DILUTION      the metric AVERAGES over Pg, so a fraction alpha of failures
                contributes alpha * (s_out - s_in) and a rare failure barely
                moves the score however severe it is. A property of the
                STATISTIC, and therefore fixable by changing the statistic.

  UNREADABILITY the anomalies are not separable from degraded normals in the
                extractor's feature space, so NO statistic built on those
                features can recover them. A property of the EXTRACTOR, and not
                fixable by any aggregator.

This experiment holds the extractor AND the per-sample scorer fixed and changes
only the aggregator. It is a 2x2:

                                  mean aggregation   tail aggregation
  ood-faces      (separable)      shallow/diagonal   near-vertical
  attribute-bald (not separable)  flat               flat (possibly worse)

THE RESULT IS THE ASYMMETRY, not the level of any single cell. If the tail
helped in both rows the story would be "the tail is simply better"; if it helped
in neither there would be no method. Improvement in exactly one cell is what
shows the two mechanisms are distinct and that only one of them is the
statistic's to fix.

attribute-bald getting WORSE under the tail is a prediction, not a defeat: the
AD study reports below-chance AUROC on the attribute scenarios once delta > 0,
meaning degraded normals outrank the real anomalies. A tail that fills with
degraded inliers must flatten or invert. Recorded here as confirmation.

SCOPE IS DELIBERATELY TWO SCENARIOS AND ONE BACKBONE. dinov2 is the backbone of
the main-paper contour figure and these are its separable and non-separable
cases, so this figure reads directly against it with no new conditions. Extra
backbones would dilute the 2x2 and cost runtime for nothing.

THE ONE THING THAT MAKES THE CLAIM CAUSAL. Per cell the score vector is computed
ONCE and aggregated twice. d, v and theta are provably identical between the
mean and the tail column because the two aggregators consume the same array --
asserted in code (:func:`aggregate_both`), not merely intended.

FD IS NOT RECOMPUTED. The dinov2_fd column is joined from the finished sweep on
(alpha, delta_pct), so the FD contours here are the same numbers as the main
figure's and the two cannot disagree. An incomplete join is a hard error.

A_knn under MEAN aggregation is a member of the E[A(x)] + C family that the
appendix unifies, so plotting knn_mean beside fd is the empirical face of that
unification -- and it preempts the objection that the mean baseline was invented
in order to be beaten.

Run::

    ./scripts/04_aggregation.sh
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from tailgen.data.registry import list_pairs
from tailgen.features.extractors import list_extractors

BACKBONE = "dinov2"
SCENARIOS = ["ood-faces", "attribute-bald"]
# The 2x2's default rows and column-family. Both are DEFAULTS, not the method:
# --backbone re-runs the identical experiment in another feature space, which is
# the only way to ask whether a row is flat because of the extractor rather than
# the aggregator. Nothing about the scorer, the aggregators, the taus, the grid
# or the calibration is a function of either flag.
DEFAULT_ALPHAS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
DEFAULT_DELTAS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
DEFAULT_TAUS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]


def tkey(t: float) -> str:
    """Column suffix for a tail fraction. Fixed 2dp so 0.1 and 0.10 are one column."""
    return f"t{t:.2f}"


# ---------------------------------------------------------------------------
# The per-sample scorer. ONE scorer, shared by both aggregators.
# ---------------------------------------------------------------------------
def knn_score(Q, R, k: int, device: str, self_offset: int | None = None,
              chunk: int = 512, stat: str = "mean") -> np.ndarray:
    """A_knn(x): the distance from x to its k nearest neighbours in R.

    ``stat="mean"`` averages the k distances, ``stat="kth"`` takes only the
    k-th -- see --knn-stat for why both exist.

    LEAVE-ONE-OUT BY INDEX, NOT BY VALUE. Scoring the reference set against
    itself puts every point at distance 0 from itself, which would bias the
    reference tail downward and inflate every calibrated ratio. Passing
    ``self_offset`` (the row of R that Q[0] is) masks each query's own row to
    +inf before the top-k. Dropping the NEAREST neighbour instead would be the
    obvious implementation and is subtly wrong: in float32 the self-distance
    comes back as ~1e-3 rather than 0, so a genuine near-duplicate can sort ahead
    of the point itself and the wrong row gets dropped.

    Euclidean distance, computed WITHOUT the mm expansion: ||a||^2 + ||b||^2 -
    2ab loses catastrophic precision exactly where the distances are small,
    which is the regime the self-match and the tightest neighbours live in.
    Measured here it is also the faster of the two.

    Chunked over queries so the (chunk x |R|) distance matrix stays small; the
    reference matrix is uploaded once by the caller.
    """
    out = np.empty(len(Q), dtype=np.float64)
    Rt = R if torch.is_tensor(R) else torch.as_tensor(R, device=device)
    for i in range(0, len(Q), chunk):
        q = torch.as_tensor(Q[i:i + chunk], device=device)
        d = torch.cdist(q, Rt, compute_mode="donot_use_mm_for_euclid_dist")
        if self_offset is not None:
            rows = torch.arange(len(q), device=d.device)
            d[rows, rows + i + self_offset] = float("inf")
        vals, _ = torch.topk(d, k, dim=1, largest=False, sorted=True)
        vals = vals.double()
        v = vals.mean(1) if stat == "mean" else vals[:, -1]
        out[i:i + chunk] = v.cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# The two aggregators.
# ---------------------------------------------------------------------------
def cvar(s: np.ndarray, tau: float) -> float:
    """Mean of the largest round(tau*N) entries of s. tau=1 is exactly the mean.

    np.partition rather than a full sort: only the membership of the top m
    matters, not their order, and this is called 7 times per cell.
    """
    n = len(s)
    m = max(1, int(round(tau * n)))
    if m >= n:
        return float(s.mean())
    return float(np.partition(s, n - m)[n - m:].mean())


def aggregate_both(s: np.ndarray, taus) -> dict:
    """Aggregate ONE score vector every way. The array is never recomputed.

    Everything downstream rests on the mean and the tail columns describing the
    same pool of the same scores, so this is the only place either aggregator is
    applied, and it takes a single array by construction.
    """
    agg = {"mean": float(s.mean())}
    for t in taus:
        agg[tkey(t)] = cvar(s, t)
    # CHECK 1: CVaR_1.0 == MEAN, to floating point. Free, and it catches an
    # off-by-one in the round(tau*N) partition immediately.
    if 1.0 in taus:
        assert abs(agg[tkey(1.0)] - agg["mean"]) < 1e-9 * max(1.0, abs(agg["mean"])), \
            f"CVaR_1.0 ({agg[tkey(1.0)]}) != MEAN ({agg['mean']})"
    return agg


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def check_same_features(cache_dir, scenario, backbone, n, seed, feats) -> str:
    """CHECK 5: the features here are byte-identical to the AD study's.

    Loaded through ad_separability's OWN loader rather than by re-reading the
    path, so a divergence in how that script resolves the cache would show up
    here as a hash mismatch instead of passing silently.
    """
    import ad_separability as AD
    other = AD.load_cache(cache_dir, scenario, backbone, n, seed)
    bad = [k for k in ("ref", "anom") if k not in other or sha(other[k]) != sha(feats[k])]
    if bad:
        raise SystemExit(f"[{scenario}] features differ from ad_separability's for {bad}")
    return sha(feats["ref"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=list_pairs(),
                   help="The 2x2's rows. Defaults to the separable/non-separable "
                        "pair; the attribute-* siblings are the other rows worth "
                        "asking for.")
    p.add_argument("--backbone", default=BACKBONE, choices=list_extractors(),
                   help="The feature space. dinov2 is the main-paper figure's.")
    p.add_argument("--n", type=int, default=9500, help="Must match the cache.")
    p.add_argument("--seed", type=int, default=0, help="Must match the cache.")
    p.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    p.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS,
                   help="Must be a subset of the cached levels.")
    p.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS,
                   help="Tail fractions for CVaR_tau, one column each. Keep 1.0: it "
                        "reproduces the mean column and is the correctness check.")
    p.add_argument("--score-k", type=int, default=5,
                   help="k for A_knn. 5, NOT 50: it matches 'kNN (k=5)' in "
                        "ad_separability.py, so that study's AUROC/AP panel is an upper "
                        "bound on what any aggregator of THIS score can recover.")
    p.add_argument("--knn-stat", choices=["mean", "kth"], default="mean",
                   help="A_knn as the MEAN of the k neighbour distances (the spec for "
                        "this experiment) or the k-TH alone (what ad_separability.py's "
                        "fit_knn actually returns). They differ; 'kth' makes the two "
                        "scripts bit-comparable, 'mean' is the smoother statistic.")
    p.add_argument("--no-l2", action="store_true",
                   help="Skip L2 normalisation. Default matches ad_separability.py, "
                        "which L2-normalises unless told otherwise.")
    p.add_argument("--standardize", action="store_true",
                   help="Also standardise on the reference set, as ad_separability.py "
                        "does after its L2 step. Off by default: a per-dimension "
                        "rescaling changes which points are in the tail, and the "
                        "aggregation claim is cleaner on plain normalised features.")
    p.add_argument("--grid-in", default=os.path.join(REPO, "output", "02_underdetermination"),
                   help="The FINISHED sweep, for the dinov2_fd column. Not recomputed.")
    p.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    p.add_argument("--out", default=os.path.join(REPO, "output", "04_aggregation"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    bb = args.backbone

    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    taus = sorted(set(float(t) for t in args.taus))
    alphas = sorted(set(float(a) for a in args.alphas))
    deltas = sorted(set(float(d) for d in args.deltas))
    t0 = time.time()

    from cache_features import dkey
    from sweep_grid import load_cache

    for sc in args.scenarios:
        tag = f"[agg {sc}/{bb}@{device}]"
        feats, meta, npz = load_cache(args.cache_dir, sc, bb, args.n, args.seed)
        ref_hash = check_same_features(args.cache_dir, sc, bb, args.n, args.seed, feats)
        f_ref, f_anom = feats["ref"], feats["anom"]
        N = len(f_ref)
        if N != args.n:
            raise SystemExit(f"{tag} --n {args.n} but the cache holds {N} rows")
        missing = [d for d in deltas if dkey(d) not in feats]
        if missing:
            raise SystemExit(f"{tag} cache has no features for deltas {missing}")
        max_anom = int(round(max(alphas) * N))
        if max_anom > len(f_anom):
            raise SystemExit(f"{tag} need {max_anom} anomalies, cache has {len(f_anom)}")

        # ---- the feature view. Fitted on the reference set only. ----
        def view(A):
            A = np.asarray(A, dtype=np.float32)
            if not args.no_l2:
                A = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None)
            return A
        R = view(f_ref)
        if args.standardize:
            mu, sd = R.mean(0), np.clip(R.std(0), 1e-12, None)
            R = ((R - mu) / sd).astype(np.float32)
            std = lambda A: ((view(A) - mu) / sd).astype(np.float32)
        else:
            std = view
        Rt = torch.as_tensor(R, device=device)

        # ---- the reference tail. Depends on neither alpha nor delta, so it is
        # computed ONCE per scenario and every calibrated column divides by it.
        s_ref = knn_score(R, Rt, args.score_k, device, self_offset=0,
                          stat=args.knn_stat)
        # CHECK 3: leave-one-out really left the point out. Two ways, because a
        # silent failure here rescales every calibrated column in the file:
        # nothing retained is at distance 0 (a duplicate row standing in for the
        # point itself), and the LOO score is STRICTLY above the naive one on a
        # sample -- which it can only be if a zero was actually removed.
        assert (s_ref > 0).all(), \
            f"{tag} {(s_ref <= 0).sum()} reference scores are 0 after excluding the " \
            f"self-match: duplicate rows in the reference set"
        naive = knn_score(R[:256], Rt, args.score_k, device, stat=args.knn_stat)
        assert (s_ref[:256] > naive).all(), \
            f"{tag} leave-one-out did not change the reference scores -- the "\
            f"self-match was not excluded"
        ref_agg = aggregate_both(s_ref, taus)
        print(f"{tag} reference tail ready, dim={R.shape[1]}, ref={ref_hash} "
              f"({time.time()-t0:.0f}s)", flush=True)

        # ---- PER DELTA, NOT PER CELL. The pools are nested prefixes, so the
        # full inlier pool and the full anomaly pool are each scored once per
        # delta and every cell's vector is a slice-and-concatenate of those.
        # 11 delta levels x 2 pools instead of 121 cells: ~5x less work.
        s_anom_all = knn_score(std(f_anom[:max_anom]), Rt, args.score_k, device,
                               stat=args.knn_stat)
        s_of = {float(lv["delta_pct"]): float(lv["s_in"]) for lv in meta.get("levels", [])}

        rows, csv_path = [], os.path.join(args.out, f"grid_{sc}.csv")
        for d in deltas:
            s_deg_all = knn_score(std(feats[dkey(d)]), Rt, args.score_k, device,
                                  stat=args.knn_stat)
            for a in alphas:
                n_anom = int(round(a * N))
                n_in = N - n_anom
                # The pool of sweep_grid.py, cell for cell.
                s = np.concatenate([s_deg_all[:n_in], s_anom_all[:n_anom]])
                assert len(s) == N
                # CHECK 2: ONE array, aggregated many ways. The mean and tail
                # columns of this row are functions of the same object, so no
                # difference between them can come from the scores.
                agg = aggregate_both(s, taus)

                row = {"scenario": sc, "alpha": a, "delta_pct": d,
                       "s_in": s_of.get(d, float("nan")), "n_inliers": n_in,
                       "n_anomalies": n_anom, "n_total": N,
                       f"{bb}_knn_mean_raw": agg["mean"],
                       f"{bb}_knn_mean": agg["mean"] / ref_agg["mean"]}
                for t in taus:
                    kt = tkey(t)
                    row[f"{bb}_knn_tail_raw_{kt}"] = agg[kt]
                    # Calibrated against the REAL data's own tail at the same
                    # tau, so the number is dimensionless and 1.0 means "as
                    # heavy-tailed as the reference".
                    row[f"{bb}_knn_tail_{kt}"] = agg[kt] / ref_agg[kt]
                    row[f"{bb}_ref_tail_{kt}"] = ref_agg[kt]
                rows.append(row)
            # Written after each delta level, so an interrupted run keeps its work.
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"{tag} delta={d:g}% done, {len(rows)}/{len(deltas)*len(alphas)} cells "
                  f"({time.time()-t0:.0f}s)", flush=True)

        df = pd.DataFrame(rows)

        # CHECK 4: at alpha=0, delta=0 the generated pool IS a clean draw from
        # the reference distribution, so both calibrated columns must sit at 1.
        # A large deviation means the calibration or the pool assembly is wrong,
        # and every contour drawn from it would be meaningless.
        base = df[(df.alpha == 0) & (df.delta_pct == 0)]
        if len(base):
            for c in [f"{bb}_knn_mean"] + [f"{bb}_knn_tail_{tkey(t)}"
                                                 for t in taus]:
                v = float(base[c].iloc[0])
                if not 0.85 <= v <= 1.15:
                    raise SystemExit(
                        f"{tag} {c} = {v:.3f} at alpha=0, delta=0; expected ~1.0. The "
                        f"clean pool should match the reference tail -- suspect the "
                        f"calibration or the pool assembly.")
            print(f"{tag} clean-pool calibration OK "
                  f"({', '.join(f'{c.split(chr(95))[-1]}={float(base[c].iloc[0]):.3f}' for c in [f'{bb}_knn_mean'] + [f'{bb}_knn_tail_{tkey(t)}' for t in taus])})",
                  flush=True)

        # ---- FD, joined from the finished sweep. Never recomputed here.
        src = os.path.join(args.grid_in, f"grid_{sc}.csv")
        if not os.path.exists(src):
            raise SystemExit(f"{tag} no finished sweep at {src} to take dinov2_fd from")
        # FD, and MMD where the sweep has it. Both are set-level distances that
        # this script never recomputes; taking them from the finished grid is
        # what makes the contours here and in the underdetermination figure one
        # set of numbers rather than two that agree by luck.
        gsrc = pd.read_csv(src)
        joined = [c for c in (f"{bb}_fd", f"{bb}_mmd") if c in gsrc.columns]
        g = gsrc[["alpha", "delta_pct"] + joined]
        # CHECK 6: the join must cover every cell. Rounded keys because the two
        # CSVs were written by different float formatters.
        for f in (df, g):
            f["alpha"] = f["alpha"].round(6)
            f["delta_pct"] = f["delta_pct"].round(6)
        n_before = len(df)
        df = df.merge(g, on=["alpha", "delta_pct"], how="left", validate="one_to_one")
        # Every joined column, not just FD: a hole in the MMD column is the same
        # failure and must not pass because FD happened to be complete.
        holes = {c: int(df[c].isna().sum()) for c in joined if int(df[c].isna().sum())}
        if len(df) != n_before or holes:
            raise SystemExit(
                f"{tag} the join is incomplete: {holes} of {len(df)} cells have no "
                f"value in {src}. Refusing to write a grid with holes in it.")
        # Column order per the schema: identity, then the set-level distances,
        # then mean, then tails.
        head = ["scenario", "alpha", "delta_pct", "s_in", "n_inliers", "n_anomalies",
                "n_total"] + joined + [f"{bb}_knn_mean", f"{bb}_knn_mean_raw"]
        df = df[head + [c for c in df.columns if c not in head]]
        df.to_csv(csv_path, index=False)
        print(f"{tag} {len(df)} cells, {'+'.join(c.split('_',1)[1] for c in joined)} "
              f"joined from {os.path.basename(src)} "
              f"-> {csv_path}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\ndone in {(time.time()-t0)/60:.1f} min. Now:  "
          f"python tailgen/experiments/plot_aggregation_2x2.py --in {args.out}")


if __name__ == "__main__":
    main()
