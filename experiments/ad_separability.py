"""Is the anomaly separable in the embedding at all? -- a per-scenario AD study.

WHY THIS EXISTS

The underdetermination grid shows that TR_q reads contamination cleanly on
scenario B and not at all on C or D. Two very different things could produce
that, and the grid cannot tell them apart:

  (a) the anomalies are not separable from inliers in the embedding, so NO
      statistic built on it could work, or
  (b) they are separable and the tail statistic discards the information.

This script settles it. For each (backbone, scenario) it fits a battery of
anomaly detectors on the reference set alone -- exactly the information TR_q
has -- and scores a balanced pool of normals against anomalies.

TWO THINGS IT MEASURES THAT A SINGLE NUMBER WOULD NOT

1. AUROC AS A FUNCTION OF DEGRADATION. Scoring anomalies against CLEAN normals
   measures the best case. The question the paper is about is whether an
   anomaly is still distinguishable from a merely DEGRADED normal, so the
   normals in the test pool are drawn from ``deg_<delta>`` and the whole
   evaluation is repeated per level. A curve that decays with delta is the
   mechanism behind diagonal iso-contours: degraded normals migrating into the
   tail and being scored as contamination. A curve that falls BELOW 0.5 says
   the detector ranks a merely degraded normal as more anomalous than a real
   anomaly -- the underdetermination pathology, seen per-sample rather than
   inferred from contour slopes.

2. A SUPERVISED CEILING. Logistic regression is fitted WITH anomaly labels. It
   does not compete with the unsupervised scorers -- it bounds them. If the
   probe separates what they cannot, the information is in the embedding and
   the SCORER is the bottleneck; if the probe fails too, the embedding is, and
   the remedy is a different backbone rather than a better statistic. It is
   drawn in black on the plots for exactly that reason.

THREE METRICS, NONE OF THEM CALIBRATED. Nothing is calibrated and no data is held
back for calibration; each detector is fitted on the reference set and the
ranking it induces over the test pool is scored directly.

  auroc   ranking quality, invariant to how rare the anomalies are. Chance 0.5.
  ap      average precision. The positives are RARE here -- alpha of the pool --
          so prevalence matters and AP is the honest companion: it weights the
          TOP of the ranking, which is the part a tail statistic reads, and its
          chance level is the prevalence itself (0.1 at alpha=0.1, not 0.5).
          A detector can hold AUROC 0.75 while its AP sits at chance.
  p_at_t  precision within a BUDGET: flag the top round(t*n) of the ranking and
          report the fraction of them that are real anomalies. Swept over
          --precision-at (default 0.05, 0.1, 0.15), one column each. Chance is
          again the prevalence. Unlike AP it names an operating point rather
          than averaging over all of them, and t == alpha is the natural one --
          as many samples flagged as there are anomalies, so precision equals
          recall there. t below alpha asks whether the very top of the ranking
          is pure; t above it asks what the extra budget buys.

THE POOLS ARE THE GRID'S POOLS. The detectors are fitted on the WHOLE reference
set Pr, and scored on exactly the Pg the sweep builds for that cell: n samples
of which round(alpha*n) are anomalies and the rest are inliers degraded at
delta. So a separability number here describes the very pool whose FD and PRDC
appear in grid_<scenario>.csv, rather than a differently-sized proxy for it.

AUROC is invariant to class prevalence, so these numbers remain comparable with
a balanced pool -- what changes is that nothing has to be subsampled.

The supervised probe needs labelled anomalies that are NOT in the test pool, so
it takes n_probe further rows from the anomaly matrix. That is why the caches
are built with max_alpha above the alpha swept: at max_alpha == alpha the test
pool consumes every anomaly and the probe has nothing left.

READS THE SAME FEATURE CACHE AS THE GRID SWEEP. ``experiments/cache_features.py``
already embeds, per scenario and backbone, the reference set, the anomaly pool
and the inlier pool at every degradation level -- which is a superset of what
this study needs. Reusing it means no GPU time here at all, and, more
importantly, that the separability numbers and the (alpha, delta) grid are
computed from BIT-IDENTICAL features, so the two analyses can be read against
each other.

Run::

    ./scripts/build_caches.sh                    # once, if not already built
    python experiments/ad_separability.py --backbones clip inception dinov2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

warnings.filterwarnings("ignore")

from tailgen.data.registry import list_pairs
from tailgen.features.extractors import STANDARD_BACKBONES, list_extractors

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SUPERVISED = "LogReg (supervised)"


def precision_at(y, s, t: float) -> float:
    """Fraction of the top t*N ranked samples that are genuine anomalies.

    The threshold-free metrics above score the whole ranking; this is the part a
    tail statistic actually reads. A budget of t is spent on the highest-scoring
    round(t*N) samples and this is the hit rate within it, so its chance level is
    the prevalence alpha -- the same as AP's. At t == alpha it is the natural
    operating point: exactly as many samples flagged as there are anomalies, so
    precision and recall coincide.

    Ties are broken by the stable argsort, i.e. by pool order; a detector that
    returns constant scores therefore reports the prevalence, not 1.0.
    """
    m = int(round(t * len(y)))
    if m <= 0:
        return float("nan")
    top = np.argsort(-np.asarray(s, float), kind="stable")[:m]
    return float(np.mean(np.asarray(y)[top]))


# ---------------------------------------------------------------------------
# Scorers. Each returns a callable X -> higher means more anomalous, fitted on
# the reference set only. Kept behind one interface so the plot and the table
# do not need to know which library a scorer came from.
# ---------------------------------------------------------------------------
def fit_knn(X, k=5):
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    return lambda Z: nn.kneighbors(Z)[0][:, -1]


def fit_mahalanobis(X):
    # Ledoit-Wolf rather than the empirical covariance: 512+ dimensions from 5000
    # samples is estimable but poorly conditioned, and the shrinkage is what
    # keeps the inverse from amplifying near-null directions into false signal.
    lw = LedoitWolf().fit(X)
    return lambda Z: lw.mahalanobis(Z)


def fit_lof(X, k=20):
    lof = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(X)
    return lambda Z: -lof.score_samples(Z)


def fit_iforest(X, seed=0):
    f = IsolationForest(n_estimators=300, random_state=seed).fit(X)
    return lambda Z: -f.score_samples(Z)


def fit_ocsvm(X, seed=0):
    m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(X)
    return lambda Z: -m.decision_function(Z)


def fit_pca(X, q=64):
    # The solver is pinned, not left to sklearn: at these dimensions it silently
    # picks the RANDOMIZED SVD, making the score a function of a hidden seed
    # (five identical calls drifted by 0.005 AUROC). "covariance_eigh"
    # eigendecomposes the d x d covariance -- the same subspace as a full SVD to
    # floating point, exactly reproducible, and 30x faster here (1.2s vs 36s).
    p = PCA(n_components=min(q, X.shape[1], len(X)),
            svd_solver="covariance_eigh").fit(X)
    return lambda Z: ((Z - p.inverse_transform(p.transform(Z))) ** 2).sum(1)


def fit_ecod(X):
    from pyod.models.ecod import ECOD
    m = ECOD().fit(X)
    return lambda Z: m.decision_function(Z)


def fit_copod(X):
    from pyod.models.copod import COPOD
    m = COPOD().fit(X)
    return lambda Z: m.decision_function(Z)


UNSUPERVISED = {
    "kNN (k=5)": fit_knn,
    "Mahalanobis": fit_mahalanobis,
    "LOF": fit_lof,
    "iForest": fit_iforest,
    "OCSVM (RBF)": fit_ocsvm,
    "PCA recon": fit_pca,
    "ECOD": fit_ecod,
    "COPOD": fit_copod,
}


# ---------------------------------------------------------------------------
# YOUR DETECTOR GOES HERE.
#
# Same interface as the battery above: fitted on the reference set alone,
# returns X -> higher means more anomalous. Adding a name here and running with
# ``--scorers "<name>" --merge <the finished csv>`` scores ONLY the new entry and
# folds it into the completed results, so the eight baselines and the supervised
# probe are not refitted and their numbers cannot move.
#
# ONE THING TO KNOW ABOUT PREPROCESSING. The battery is fitted on L2-normalised,
# standardised features -- reasonable for a detector comparison, but NOT what the
# set-level metrics see: tailgen/metrics/registry.py works on the raw cached
# features. So a per-sample statistic taken straight out of a metric belongs in
# RAW_VIEW, or the number here is not the statistic the grid actually computes.
#
# ---------------------------------------------------------------------------
# Keyed by BASE name. A scorer listed in NEEDS_PARAMS is handed --score-k and
# --score-r and reports itself as "<base> (k=..., r=...)", so runs at different
# settings are distinct rows that merge and plot side by side instead of
# silently overwriting each other.
NEW_SCORERS: dict = {}
# A scorer named here is fitted and scored on the RAW cached features rather
# than the battery's standardised view, so a per-sample statistic lifted out of a
# set-level metric measures the same thing here that it does in the grid.
RAW_VIEW: set = set()
NEEDS_PARAMS: set = set()


ALL_SCORERS = {**UNSUPERVISED, **NEW_SCORERS}


def is_new(name: str) -> bool:
    """Is this row a candidate detector, with or without its parameter suffix?"""
    return any(name == b or name.startswith(b + " (") for b in NEW_SCORERS)


def scorer_order(names) -> list:
    """Baselines in their declared order, then new detectors, then the ceiling."""
    names = list(names)
    return ([n for n in UNSUPERVISED if n in names]
            + sorted(n for n in names if is_new(n))
            + ([SUPERVISED] if SUPERVISED in names else []))


def load_cache(cache_dir: str, scenario: str, backbone: str, n: int, seed: int):
    """The npz written by experiments/cache_features.py, as a dict of arrays."""
    stem = os.path.join(cache_dir, f"{scenario}_{backbone}_n{n}_seed{seed}")
    if not os.path.exists(stem + ".npz"):
        raise SystemExit(
            f"no cache at {stem}.npz\nBuild it first:  ./scripts/build_caches.sh")
    with np.load(stem + ".npz") as z:
        return {k: z[k] for k in z.files}


def make_prep(train, l2=True):
    """Fit L2-normalise-then-standardise on the training split, return the map.

    Returned rather than applied, because the training split does not depend on
    delta: fitting it once and reusing it across levels is what lets the
    DETECTORS be fitted once as well.
    """
    def norm(A):
        return A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None) if l2 else A
    sc = StandardScaler().fit(norm(train))
    return lambda A: sc.transform(norm(A))


def prep(train, *others, l2=True):
    """Convenience wrapper: fit on ``train`` and transform everything."""
    tf = make_prep(train, l2=l2)
    return (tf(train),) + tuple(tf(o) for o in others)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list_pairs(), choices=list_pairs())
    ap.add_argument("--backbones", nargs="+", default=["clip"],
                    choices=list_extractors(),
                    help="Any registered extractor whose cache exists. A "
                         "domain-trained one (dae) is read exactly like a pretrained "
                         "one: this study never touches an image, only the cache.")
    ap.add_argument("--deltas", type=float, nargs="+", default=None,
                    help="Degradation levels to evaluate. Default: every level the "
                         "cache holds. Must be a subset of them -- the warp is a "
                         "pixel-space operation and cannot be synthesised here.")
    ap.add_argument("--n", type=int, default=9500, help="Must match the cache.")
    ap.add_argument("--alpha", type=float, default=0.1,
                    help="Contamination of the test pool, as the grid defines it. The "
                         "pool is n samples, round(alpha*n) of them anomalies.")
    ap.add_argument("--n-train", type=int, default=None,
                    help="Reference images fitted on. Default: all of them.")
    ap.add_argument("--n-probe", type=int, default=500,
                    help="Labelled anomalies for the supervised ceiling, disjoint from "
                         "the test pool. Its negatives are the full train split.")
    ap.add_argument("--precision-at", type=float, nargs="+", default=[0.05, 0.1, 0.15],
                    help="Budgets t for Precision@t: the hit rate among the top "
                         "round(t*n) ranked samples. One column p_at_<t> each. Chance "
                         "is the prevalence alpha, so t == alpha is the operating point "
                         "where precision and recall coincide.")
    ap.add_argument("--no-l2", action="store_true", help="Skip L2 normalisation.")
    ap.add_argument("--score-k", type=int, default=50,
                    help="k for the candidate detector's neighbourhood. Matches "
                         "sweep_grid.py's --score-k, so the AD study and the grid "
                         "measure the same statistic. Reported in the scorer's name.")
    ap.add_argument("--score-r", type=int, default=20,
                    help="Rank of the local reference subspace. Matches "
                         "sweep_grid.py's --score-r. Reported in the scorer's name.")
    ap.add_argument("--scorers", nargs="+", default=None,
                    help="Fit and score only these. Default: the whole battery plus the "
                         "supervised ceiling. Use with --merge to add a detector to a "
                         "finished run without refitting the ones already in it.")
    ap.add_argument("--plot-only", default=None,
                    help="Redraw the figures from a finished ad_*.csv and exit. Fits "
                         "nothing -- use it after changing the plot, so the numbers "
                         "cannot move when only the drawing was meant to.")
    ap.add_argument("--merge", default=None,
                    help="A finished ad_*.csv. Its rows are carried through unchanged "
                         "except where this run recomputes the same "
                         "(backbone, scenario, delta_pct, scorer), which is an error "
                         "unless --overwrite is given.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow this run to replace rows already present in --merge.")
    ap.add_argument("--csv-name", default=None,
                    help="Output file name. Default: ad_<backbones>.csv")
    ap.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    ap.add_argument("--out", default=os.path.join(REPO, "output", "ad_separability"))
    ap.add_argument("--seed", type=int, default=0, help="Must match the cache.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.plot_only:
        df = pd.read_csv(args.plot_only, float_precision="round_trip")
        for backbone in sorted(df.backbone.unique()):
            print(f"-> {plot(df[df.backbone == backbone], args.out, backbone)}")
        return

    want = args.scorers or (list(ALL_SCORERS) + [SUPERVISED])
    unknown = [n for n in want if n not in ALL_SCORERS and n != SUPERVISED]
    if unknown:
        raise SystemExit(f"unknown scorer(s) {unknown}; available: "
                         f"{list(ALL_SCORERS) + [SUPERVISED]}")
    todo = {n: ALL_SCORERS[n] for n in want if n != SUPERVISED}
    do_supervised = SUPERVISED in want

    rows, t0 = [], time.time()

    for backbone in args.backbones:
        for sc in args.scenarios:
            feats = load_cache(args.cache_dir, sc, backbone, args.n, args.seed)
            ref, anom = feats["ref"], feats["anom"]
            cached = sorted(float(k[4:]) for k in feats if k.startswith("deg_"))
            deltas = sorted(set(args.deltas)) if args.deltas else cached
            missing = [d for d in deltas if f"deg_{d:g}" not in feats]
            if missing:
                raise SystemExit(f"[{backbone}/{sc}] cache has no features for deltas "
                                 f"{missing} (cached: {cached})")

            n_train = args.n_train or len(ref)
            n_anom = int(round(args.alpha * args.n))
            n_norm = args.n - n_anom
            need_anom = n_anom + args.n_probe
            if len(ref) < n_train or len(anom) < need_anom:
                raise SystemExit(
                    f"[{backbone}/{sc}] needs {n_train} reference and {need_anom} anomaly "
                    f"rows, cache has {len(ref)} and {len(anom)}. Rebuild with a larger "
                    f"--max-alpha (the probe needs anomalies the test pool does not use).")

            # The reference set is fitted on; the test normals come from the
            # inlier pool, a DISJOINT draw of the same seeded shuffle, so no
            # scored image was ever fitted on.
            train = ref[:n_train]
            test_pos = anom[:n_anom]
            probe_pos = anom[n_anom:n_anom + args.n_probe]

            # NOTHING FITTED DEPENDS ON DELTA. The scaler is fitted on the
            # reference set, the detectors on the reference set, and the probe on
            # the reference set plus held-out anomalies -- delta only changes the
            # test NORMALS. So everything is fitted once here and merely scored
            # inside the loop; doing it per level costs 11x for identical models.
            # Two views of the same rows. "prep" is the battery's convention
            # (L2-normalise, then standardise on the reference set); "raw" is what
            # the set-level metrics in tailgen/metrics/ actually see. A scorer
            # listed in RAW_VIEW is fitted and scored on the raw one, so a
            # per-sample statistic lifted out of a metric measures the same thing
            # here that it does there.
            tf = make_prep(train, l2=not args.no_l2)
            views = {
                "prep": (tf, tf(train), tf(test_pos), tf(probe_pos)),
                "raw": ((lambda A: A), train, test_pos, probe_pos),
            }
            fitted = {}
            for name, fit in todo.items():
                v = "raw" if name in RAW_VIEW else "prep"
                if name in NEEDS_PARAMS:
                    f = fit(views[v][1], k=args.score_k, r=args.score_r)
                    # The settings travel in the reported name so runs at
                    # different (k, r) coexist in one merged CSV.
                    label = f"{name} (k={args.score_k}, r={args.score_r})"
                else:
                    f, label = fit(views[v][1]), name
                fitted[label] = (f, v)

            # Supervised ceiling. Negatives are the SAME full training split the
            # unsupervised detectors see; the labelled anomalies are disjoint
            # from the test pool, so nothing it is scored on was fitted on.
            # class_weight balances the n_train : n_probe ratio.
            if do_supervised:
                _, tr_p, _, probe_p = views["prep"]
                lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                    np.r_[tr_p, probe_p], np.r_[np.zeros(len(tr_p)), np.ones(len(probe_p))])
                fitted[SUPERVISED] = (lr.decision_function, "prep")
            print(f"[{backbone}/{sc}] fitted {len(fitted)} scorers on {n_train} "
                  f"reference ({time.time() - t0:.0f}s)", flush=True)

            needed = {v for _, v in fitted.values()}
            for delta in deltas:
                norms = feats[f"deg_{delta:g}"][:n_norm]
                # One test matrix per view in play, built once and shared.
                Xte_of = {v: np.r_[views[v][0](norms), views[v][2]] for v in needed}
                y = np.r_[np.zeros(n_norm), np.ones(n_anom)]
                scores = {name: f(Xte_of[v]) for name, (f, v) in fitted.items()}

                for name, s in scores.items():
                    prec = {f"p_at_{t:g}": precision_at(y, s, t)
                            for t in args.precision_at}
                    rows.append({**prec,
                        "backbone": backbone, "scenario": sc, "delta_pct": delta,
                        "scorer": name, "supervised": name == SUPERVISED,
                        "auroc": roc_auc_score(y, s),
                        "ap": average_precision_score(y, s),
                        "ap_chance": float(y.mean()),
                        "p_at_chance": float(y.mean()),
                        "alpha": args.alpha, "n_train": n_train,
                        "n_test_norm": n_norm, "n_test_anom": n_anom,
                    })
            print(f"[{backbone}/{sc}] fit {n_train}, test {n_norm}+{n_anom} "
                  f"(alpha={args.alpha}), {len(deltas)} levels x "
                  f"{len(fitted)} scorers, dim={ref.shape[1]} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)

    if args.merge:
        # Carry the finished run through untouched and add only what is new. The
        # completed rows are not recomputed, so they cannot move -- which is the
        # whole point of running one detector against a finished battery.
        done = pd.read_csv(args.merge, float_precision="round_trip")
        ID = ["backbone", "scenario", "delta_pct", "scorer"]
        clash = done.merge(df[ID].drop_duplicates(), on=ID)
        if len(clash) and not args.overwrite:
            raise SystemExit(
                f"{len(clash)} rows of {args.merge} would be recomputed by this run "
                f"(scorers {sorted(clash.scorer.unique())}). Pass --overwrite to "
                f"replace them, or --scorers to name only the new detector.")
        keep = done.merge(df[ID].drop_duplicates(), on=ID, how="left", indicator=True)
        keep = done[keep["_merge"].to_numpy() == "left_only"]
        # Align the two frames' columns before stacking; a finished CSV written by
        # an older revision may simply not have a column this run added.
        df = pd.concat([keep, df], ignore_index=True)[
            list(dict.fromkeys(list(done.columns) + list(df.columns)))]
        print(f"merged: {len(keep)} rows carried over from {args.merge}, "
              f"{len(rows)} newly computed")

    csv = os.path.join(args.out, args.csv_name or f"ad_{'_'.join(args.backbones)}.csv")
    if os.path.abspath(csv) == os.path.abspath(args.merge or ""):
        raise SystemExit(f"refusing to overwrite the finished run at {csv}; "
                         f"pass --out or --csv-name")
    df.to_csv(csv, index=False)

    order = scorer_order(df.scorer.unique())
    ds = sorted(df.delta_pct.unique())
    for delta in (ds[0], ds[-1]):
        d = df[df.delta_pct == delta]
        prec_cols = [(f"p_at_{t:g}", f"{args.alpha:g} (the prevalence)")
                     for t in sorted(args.precision_at) if f"p_at_{t:g}" in df.columns]
        for metric, chance in ((("auroc", "0.5"), ("ap", f"{args.alpha:g} (the prevalence)"))
                               + tuple(prec_cols)):
            print(f"\n{metric.upper()} at delta={delta:g}%   chance = {chance}\n")
            print(d.pivot_table(index="scorer", columns=["backbone", "scenario"],
                                values=metric).reindex(order).round(3).to_string())
    print(f"\n-> {csv}")
    for backbone in args.backbones:
        print(f"-> {plot(df[df.backbone == backbone], args.out, backbone)}")


def plot(df: pd.DataFrame, out_dir: str, backbone: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    scenarios = sorted(df.scenario.unique())
    # Derived from the data, not from the module: a merged CSV holds whatever
    # detectors have been run against it so far, which need not be the battery.
    names = scorer_order(df.scorer.unique())
    cmap = plt.get_cmap("tab10")
    colour = {n: cmap(i % 10) for i, n in enumerate(UNSUPERVISED)}
    colour[SUPERVISED] = "black"      # the ceiling, deliberately not a tab10 hue
    # A new detector gets BLACK SOLID, thick, with a white halo. Every free tab10
    # hue is close enough to one of the eight baselines to be misread as one --
    # dark red against iForest's red especially -- so the candidate is separated
    # by style instead. It then pairs visually with the black DASHED ceiling,
    # which is the line it should be read against anyway.
    for n in names:
        if is_new(n):
            colour[n] = "black"

    # AP's chance level is the prevalence, not 0.5 -- the positives are rare
    prev = float(df.ap_chance.iloc[0])
    # The precision panels come from whatever budgets the CSV holds, so a run
    # with different --precision-at plots itself without touching this function.
    budgets = sorted(float(c[len("p_at_"):]) for c in df.columns
                     if c.startswith("p_at_") and c != "p_at_chance")
    chance = {"auroc": 0.5, "ap": prev}
    panels = [("auroc", "AUROC"), ("ap", "average precision")]
    for t in budgets:
        chance[f"p_at_{t:g}"] = prev
        panels.append((f"p_at_{t:g}", rf"Precision@{t:g}"))
    # PRECISION@t IS CAPPED AT alpha/t AND THE PANEL MUST SAY SO. Flagging the
    # top round(t*N) samples when only alpha*N anomalies exist means a PERFECT
    # detector scores alpha/t, not 1: at alpha=0.1 the ceiling is 1.0 at t=0.05
    # but only 0.667 at t=0.15. Without the line drawn, the widest budget reads
    # as the worst detector when it may be the saturated one.
    ceiling = {f"p_at_{t:g}": min(1.0, prev / t) for t in budgets}
    fig, axes = plt.subplots(len(panels), len(scenarios),
                             figsize=(4.3 * len(scenarios), 4.3 * len(panels)),
                             squeeze=False, sharey="row", sharex=True)
    for j, sc in enumerate(scenarios):
      for row, (metric, label) in enumerate(panels):
        ax = axes[row][j]
        for n in names:
            d = df[(df.scenario == sc) & (df.scorer == n)].sort_values("delta_pct")
            if d.empty:
                continue
            sup, cand = n == SUPERVISED, is_new(n)
            # No marker on the candidate: at this line width the markers read as
            # dashes, and the ceiling is the dashed line.
            ax.plot(d.delta_pct, d[metric], marker="" if cand else "o", ms=3,
                    lw=3.0 if cand else (2.6 if sup else 1.5),
                    ls="--" if sup else "-",
                    color=colour.get(n, "0.5"), label=n,
                    zorder=6 if cand else (5 if sup else 2),
                    path_effects=[pe.Stroke(linewidth=5.0, foreground="white"),
                                  pe.Normal()] if cand else None)
        ax.axhline(chance[metric], color="0.6", lw=0.8, ls=":")
        cap = ceiling.get(metric)
        if cap is not None and cap < 0.999:
            ax.axhline(cap, color="0.35", lw=0.9, ls="-.")
            if j == 0:
                ax.text(0.02, cap + 0.02, f"ceiling {cap:.2f}", fontsize=6.5,
                        color="0.35", transform=ax.get_yaxis_transform(
                            which="grid"), ha="left")
        # Full [0, 1] range, not clipped to [0.5, 1]: values BELOW chance are a
        # real result, not noise -- they mean the detector ranks a merely
        # degraded normal as more anomalous than an actual anomaly.
        ax.set_ylim(-0.03, 1.02)
        ax.grid(alpha=0.25)
        if row == 0:
            ax.set_title(f"scenario {sc}", fontsize=12)
        if row == len(panels) - 1:
            ax.set_xlabel(r"degradation $\delta$ (% of width)")
        if j == 0:
            ax.set_ylabel(label)
    axes[0][0].legend(fontsize=7.5, loc="lower left", ncol=2, framealpha=0.9)
    fig.suptitle(
        f"Separability of the injected anomalies in {backbone} space\n"
        "fitted on the reference set only; normals in the test pool are degraded at "
        r"$\delta$.  Dotted grey: chance (0.5 for AUROC, the prevalence "
        f"{prev:g} for AP and Precision@t).\n"
        "Dash-dot: the ceiling alpha/t a perfect detector reaches when the budget "
        "exceeds the number of anomalies.",
        fontsize=11)
    # The suptitle needs a fixed ~1.2in, not a fixed FRACTION: at two panels 0.90
    # was right, at five it left a third of the figure blank.
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.2 / (4.3 * len(panels))))
    p = os.path.join(out_dir, f"ad_separability_{backbone}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    main()
