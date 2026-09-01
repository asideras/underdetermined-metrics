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

TWO METRICS, BOTH THRESHOLD-FREE. Nothing is calibrated and no data is held
back for calibration; each detector is fitted on the reference set and the
ranking it induces over the test pool is scored directly.

  auroc   ranking quality, invariant to how rare the anomalies are. Chance 0.5.
  ap      average precision. The positives are RARE here -- alpha of the pool --
          so prevalence matters and AP is the honest companion: it weights the
          TOP of the ranking, which is the part a tail statistic reads, and its
          chance level is the prevalence itself (0.1 at alpha=0.1, not 0.5).
          A detector can hold AUROC 0.75 while its AP sits at chance.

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

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SUPERVISED = "LogReg (supervised)"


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
                    choices=["clip", "inception", "dinov2"])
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
    ap.add_argument("--no-l2", action="store_true", help="Skip L2 normalisation.")
    ap.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    ap.add_argument("--out", default=os.path.join(REPO, "output", "ad_separability"))
    ap.add_argument("--seed", type=int, default=0, help="Must match the cache.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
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
            tf = make_prep(train, l2=not args.no_l2)
            Xtr, Xte_p, Xpr_p = tf(train), tf(test_pos), tf(probe_pos)
            fitted = {name: fit(Xtr) for name, fit in UNSUPERVISED.items()}

            # Supervised ceiling. Negatives are the SAME full training split the
            # unsupervised detectors see; the labelled anomalies are disjoint
            # from the test pool, so nothing it is scored on was fitted on.
            # class_weight balances the n_train : n_probe ratio.
            lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                np.r_[Xtr, Xpr_p], np.r_[np.zeros(len(Xtr)), np.ones(len(Xpr_p))])
            fitted[SUPERVISED] = lr.decision_function
            print(f"[{backbone}/{sc}] fitted {len(fitted)} scorers on {n_train} "
                  f"reference ({time.time() - t0:.0f}s)", flush=True)

            for delta in deltas:
                Xte = np.r_[tf(feats[f"deg_{delta:g}"][:n_norm]), Xte_p]
                y = np.r_[np.zeros(n_norm), np.ones(len(Xte_p))]
                scores = {name: f(Xte) for name, f in fitted.items()}

                for name, s in scores.items():
                    rows.append({
                        "backbone": backbone, "scenario": sc, "delta_pct": delta,
                        "scorer": name, "supervised": name == SUPERVISED,
                        "auroc": roc_auc_score(y, s),
                        "ap": average_precision_score(y, s),
                        "ap_chance": float(y.mean()),
                        "alpha": args.alpha, "n_train": len(Xtr),
                        "n_test_norm": n_norm, "n_test_anom": n_anom,
                    })
            print(f"[{backbone}/{sc}] fit {n_train}, test {n_norm}+{n_anom} "
                  f"(alpha={args.alpha}), {len(deltas)} levels x "
                  f"{len(UNSUPERVISED) + 1} scorers, dim={ref.shape[1]} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    csv = os.path.join(args.out, f"ad_{'_'.join(args.backbones)}.csv")
    df.to_csv(csv, index=False)

    order = list(UNSUPERVISED) + [SUPERVISED]
    ds = sorted(df.delta_pct.unique())
    for delta in (ds[0], ds[-1]):
        d = df[df.delta_pct == delta]
        for metric, chance in (("auroc", "0.5"), ("ap", f"{args.alpha:g} (the prevalence)")):
            print(f"\n{metric.upper()} at delta={delta:g}%   chance = {chance}\n")
            print(d.pivot_table(index="scorer", columns=["backbone", "scenario"],
                                values=metric).reindex(order).round(3).to_string())
    print(f"\n-> {csv}")
    for backbone in args.backbones:
        print(f"-> {plot(df[df.backbone == backbone], args.out, backbone)}")


def plot(df: pd.DataFrame, out_dir: str, backbone: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = sorted(df.scenario.unique())
    names = list(UNSUPERVISED) + [SUPERVISED]
    cmap = plt.get_cmap("tab10")
    colour = {n: cmap(i % 10) for i, n in enumerate(UNSUPERVISED)}
    colour[SUPERVISED] = "black"      # the ceiling, deliberately not a tab10 hue

    # AP's chance level is the prevalence, not 0.5 -- the positives are rare
    chance = {"auroc": 0.5, "ap": float(df.ap_chance.iloc[0])}
    panels = (("auroc", "AUROC"), ("ap", "average precision"))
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
            sup = n == SUPERVISED
            ax.plot(d.delta_pct, d[metric], marker="o", ms=3,
                    lw=2.6 if sup else 1.5, ls="--" if sup else "-",
                    color=colour[n], label=n, zorder=5 if sup else 2)
        ax.axhline(chance[metric], color="0.6", lw=0.8, ls=":")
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
        r"$\delta$.  Dotted grey: chance (0.5 for AUROC, the prevalence for AP).",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    p = os.path.join(out_dir, f"ad_separability_{backbone}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    main()
