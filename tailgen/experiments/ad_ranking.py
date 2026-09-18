"""Can any feature space + anomaly detector rank a hand with the wrong number of fingers?

THE QUESTION. The zoo's tail statistic is one detector (A_knn) in one space. This asks
what the paper needs: across REPRESENTATIONS and DETECTORS, is a semantically impossible
sample -- a cleanly rendered hand with six fingers -- ranked above a perfect one? A
negative answer is only worth stating if it holds for every combination.

THE LABELS are ordinal, assigned by hand on a SHUFFLED sheet so the ranking under test
cannot anchor them:

    3  not a hand at all (the ADM's collapsed mode)   -- extreme semantic failure
    2  a hand, but the finger count is wrong          -- subtle semantic failure
    1  a perfect hand

PAIRWISE, NOT ONE-VS-REST: class 3 is trivially far from the real manifold and would
dominate any average. 2v1 carries the claim; 3v1 is the positive control that the
detectors work at all when the failure is also distributional.

MULTIPLE RUNS. Each run fits every detector on a fresh random 80% of the reference
embeddings, so the spread reported is reference-set sampling variability and every
detector varies -- ECOD, COPOD and kNN are deterministic given their fitting set, and
would otherwise show no spread at all.

FITTING IS UNSUPERVISED AND ON REAL DATA ONLY. Labels are used to evaluate the ranking,
never to fit.

    python tailgen/experiments/ad_ranking.py --labels manual_annotations/hands128_adm/label225_TEMPLATE.csv --tex output/ad_ranking.tex
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRACTORS = ["inception", "clip", "dinov2"]
PAIRS = [(2, 1), (3, 1)]
LABELS = {"kNN": "$k$NN", "Mahalanobis": "Mahalanobis", "LOF": "LOF", "IForest": "IForest",
          "OCSVM": "OCSVM", "PCA": "PCA recon", "ECOD": "ECOD", "COPOD": "COPOD"}


def detector_scores(name, ref, test, seed, knn_k, ocsvm_n):
    """Fit on ``ref`` only; higher score = more anomalous."""
    if name == "kNN":
        n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        return NearestNeighbors(n_neighbors=knn_k).fit(n(ref)).kneighbors(n(test))[0].mean(1)
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD
    from pyod.models.iforest import IForest
    from pyod.models.ocsvm import OCSVM

    sc = StandardScaler().fit(ref)
    R, T = sc.transform(ref), sc.transform(test)
    if name == "Mahalanobis":
        # Same settings as ad_separability.py: Ledoit-Wolf shrinkage keeps the inverse
        # covariance from amplifying near-null directions.
        from sklearn.covariance import LedoitWolf
        return LedoitWolf().fit(R).mahalanobis(T)
    if name == "LOF":
        from sklearn.neighbors import LocalOutlierFactor
        return -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(R).score_samples(T)
    if name == "PCA":
        # covariance_eigh pinned as in ad_separability.py: the auto solver is randomized here.
        from sklearn.decomposition import PCA
        p = PCA(n_components=min(64, R.shape[1], len(R)), svd_solver="covariance_eigh").fit(R)
        return ((T - p.inverse_transform(p.transform(T))) ** 2).sum(1)
    if name == "IForest":
        det = IForest(n_estimators=200, random_state=seed)
    elif name == "OCSVM":
        det = OCSVM(kernel="rbf", nu=0.1)
        if ocsvm_n and len(R) > ocsvm_n:
            R = R[np.random.default_rng(seed).choice(len(R), ocsvm_n, replace=False)]
    elif name == "ECOD":
        det = ECOD()
    elif name == "COPOD":
        det = COPOD()
    det.fit(R)
    return det.decision_function(T)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--key", default="manual_annotations/hands128_adm/label225_KEY.csv")
    p.add_argument("--out-dir", default="output/08_hands_eval")
    p.add_argument("--model", default="adm-hands128")
    p.add_argument("--extractors", nargs="+", default=EXTRACTORS)
    p.add_argument("--detectors", nargs="+", default=list(LABELS))
    p.add_argument("--runs", type=int, default=5, help="Fits per cell, each on a fresh subsample.")
    p.add_argument("--ref-frac", type=float, default=0.8, help="Reference fraction fitted per run.")
    p.add_argument("--knn-k", type=int, default=5)
    p.add_argument("--ocsvm-subsample", type=int, default=5000)
    p.add_argument("--csv", default="output/ad_ranking.csv")
    p.add_argument("--tex", default=None)
    p.add_argument("--probe-csv", default="output/probe_labels.csv",
                   help="If present, the supervised probe is appended below a rule as the "
                        "upper bound on what each space contains, with its permuted-label null.")
    args = p.parse_args()

    lab = pd.read_csv(args.labels)
    if lab["label"].isna().any():
        raise SystemExit(f"{args.labels}: unfilled labels")
    df = pd.read_csv(args.key).merge(lab[["cell", "label"]], on="cell")
    y, rows = df["label"].to_numpy().astype(int), df["row"].to_numpy().astype(int)
    prev = {f"{a}v{b}": float((y[np.isin(y, (a, b))] == a).mean()) for a, b in PAIRS}
    print(f"[ad] {len(df)} labelled: " + ", ".join(f"{c}:{(y == c).sum()}" for c in (3, 2, 1))
          + " | AP of a random ranker = " + ", ".join(f"{k} {v:.3f}" for k, v in prev.items()))

    recs = []
    for be in args.extractors:
        ref = np.load(os.path.join(args.out_dir, "features", f"real_{be}.npy")).astype(np.float32)
        test = np.load(os.path.join(args.out_dir, "features", f"{args.model}_{be}.npy")).astype(np.float32)[rows]
        for det in args.detectors:
            acc = {f"{m}_{a}v{b}": [] for a, b in PAIRS for m in ("ap", "auc")}
            for run in range(args.runs):
                rng = np.random.default_rng(1000 * run + 7)
                sub = rng.choice(len(ref), int(args.ref_frac * len(ref)), replace=False)
                s = detector_scores(det, ref[sub], test, run, args.knn_k, args.ocsvm_subsample)
                for a, b in PAIRS:
                    m = np.isin(y, (a, b)); yy = (y[m] == a).astype(int)
                    acc[f"ap_{a}v{b}"].append(average_precision_score(yy, s[m]))
                    acc[f"auc_{a}v{b}"].append(roc_auc_score(yy, s[m]))
            rec = {"extractor": be, "detector": det}
            for k, v in acc.items():
                rec[f"{k}_mean"], rec[f"{k}_std"] = float(np.mean(v)), float(np.std(v))
            recs.append(rec)
            print(f"  {be:<10s} {det:<8s} AP 2v1 {rec['ap_2v1_mean']:.3f}"
                  f" | AP 3v1 {rec['ap_3v1_mean']:.3f}"
                  f" | AUC 2v1 {rec['auc_2v1_mean']:.3f} | AUC 3v1 {rec['auc_3v1_mean']:.3f}", flush=True)

    out = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    out.to_csv(args.csv, index=False)
    print(f"\n[ad] -> {args.csv}")

    if args.tex:
        cell = lambda r, k: f"{r[k+'_mean']:.3f}"
        cell_pm = lambda m, sd: f"{m:.3f}\\,$\\pm$\\,{sd:.3f}"
        L = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{ll" + "rr" * len(args.extractors) + "}", r"\hline",
             " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{b}}}" for b in args.extractors) + r" \\",
             " & " + " & ".join([""] + [r"AP$_{2\text{v}1}$ & AP$_{3\text{v}1}$"] * len(args.extractors)) + r" \\",
             r"\hline",
             # AP has no fixed chance level: a random ranker scores the prevalence, and
             # without this row 0.157 reads as a score rather than as noise.
             r"\multicolumn{2}{l}{\it Random (prevalence)} & "
             + " & ".join([f"{prev['2v1']:.3f}", f"{prev['3v1']:.3f}"] * len(args.extractors))
             + r" \\", r"\hline"]
        for det in args.detectors:
            cells = []
            for be in args.extractors:
                r = out[(out.extractor == be) & (out.detector == det)].iloc[0]
                cells += [cell(r, "ap_2v1"), cell(r, "ap_3v1")]
            L.append(f"\\multicolumn{{2}}{{l}}{{{LABELS[det]}}} & " + " & ".join(cells) + r" \\")
        if args.probe_csv and os.path.exists(args.probe_csv):
            # Same columns, so the probe reads as another way of interrogating the SAME
            # space: unsupervised above the rule, supervised upper bound below it.
            pr = pd.read_csv(args.probe_csv)
            L.append(r"\hline")
            q = pr[pr.setting == "labels"]
            cells = []
            for be in args.extractors:
                r = q[q.extractor == be].set_index("pair")
                cells += [f'{r.at[p_, "ap"]:.3f}' for p_ in ("2v1", "3v1")]
            L.append(r"\multicolumn{2}{l}{Supervised Probe} & " + " & ".join(cells) + r" \\")
        L += [r"\hline", r"\end{tabular}",
              rf"\caption{{Average precision for ranking {args.model} samples by anomaly, "
              rf"mean over {args.runs} fits on random {int(100*args.ref_frac)}\% subsets of the "
              rf"reference embeddings. \textbf{{2v1}}: hands with the wrong finger count against perfect "
              rf"hands; \textbf{{3v1}}: collapsed non-hands against perfect hands. A random ranker scores "
              rf"the prevalence, {prev['2v1']:.3f} and {prev['3v1']:.3f} respectively. Below the rule, a "
              rf"supervised probe (logistic regression, 5-fold CV on the labels, averaged over "
              rf"five splits) bounds what each space "
              rf"CONTAINS rather than what a detector recovers from it. Every detector "
              rf"separates the extreme failure and none separates the subtle one.}}",
              r"\label{tab:ad-ranking}", r"\end{table}"]
        open(args.tex, "w").write("\n".join(L) + "\n")
        print(f"[ad] -> {args.tex}")


if __name__ == "__main__":
    main()
