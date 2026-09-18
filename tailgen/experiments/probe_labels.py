"""Is finger count DECODABLE from the pretrained features? A supervised upper bound.

Not a method -- it fits on the hand labels, which nobody has in the wild. Its only job is
to separate two conclusions behind the failure of every unsupervised detector:

  probe ~ chance   the features do not encode finger count; no distance/density/one-class
                   method over them can work, and only patch-level or structural signals remain.
  probe >> chance  the information IS there and pooled-embedding detectors do not use it.

Plain 5-fold stratified CV, one fixed L2 strength, out-of-fold scores. A label-permuted
run alongside says what this protocol returns when there is nothing to find.

    python tailgen/experiments/probe_labels.py --labels manual_annotations/hands128_adm/label225_TEMPLATE.csv
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIRS = [(2, 1), (3, 1)]


def cv_scores(X, y, C, folds, seed):
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        s[te] = clf.decision_function(X[te])
    return s


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--key", default="manual_annotations/hands128_adm/label225_KEY.csv")
    p.add_argument("--out-dir", default="output/08_hands_eval")
    p.add_argument("--model", default="adm-hands128")
    p.add_argument("--extractors", nargs="+", default=["inception", "clip", "dinov2"])
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5,
                   help="CV splits; the row reports mean +- std over them.")
    p.add_argument("--csv", default="output/probe_labels.csv")
    args = p.parse_args()

    lab = pd.read_csv(args.labels)
    df = pd.read_csv(args.key).merge(lab[["cell", "label"]], on="cell")
    y_all, rows = df["label"].to_numpy().astype(int), df["row"].to_numpy().astype(int)
    recs = []
    for be in args.extractors:
        F = np.load(os.path.join(args.out_dir, "features", f"{args.model}_{be}.npy")).astype(np.float32)[rows]
        for a, b in PAIRS:
            m = np.isin(y_all, (a, b))
            X, y = F[m], (y_all[m] == a).astype(int)
            for tag in ("labels", "permuted"):
                aps, aucs = [], []
                for rep in range(args.repeats):
                    yy = y if tag == "labels" else np.random.default_rng(rep).permutation(y)
                    sc = cv_scores(X, yy, args.C, args.folds, args.seed + rep)
                    aps.append(average_precision_score(yy, sc))
                    aucs.append(roc_auc_score(yy, sc))
                rec = {"extractor": be, "pair": f"{a}v{b}", "setting": tag,
                       "prevalence": float(y.mean()), "n_pos": int(y.sum()), "n": len(y),
                       "ap": float(np.mean(aps)), "ap_std": float(np.std(aps)),
                       "auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs))}
                recs.append(rec)
                print(f"  {be:<10s} {rec['pair']:<4s} {tag:<9s} AP {rec['ap']:.3f} "
                      f"AUC {rec['auc']:.3f}   (chance AP {rec['prevalence']:.3f})", flush=True)
    out = pd.DataFrame(recs)
    out.to_csv(args.csv, index=False)
    print(f"\n[probe] -> {args.csv}  (C={args.C}, {args.folds}-fold, seed {args.seed})")


if __name__ == "__main__":
    main()
