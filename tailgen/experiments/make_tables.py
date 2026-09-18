"""LaTeX for the diagnostic result: nothing detects a wrong finger count, everything detects a non-hand.

WHAT IS ON TRIAL IS THE FEATURE SPACE, not the detector. Inception, CLIP and DINOv2 are
the spaces FD, precision/recall and density/coverage are computed in; the five detectors
are five different ways of asking each space "is this sample unlike the real data?", so
that a negative result cannot be blamed on one particular scoring rule. The supervised
linear probe closes the same question from above: it is the upper bound on what the space
CONTAINS, with a label-permuted null beside it -- at 21 positives that null is not 0.5 and
has to be shown rather than assumed.

TWO COLUMNS PER PAIR. AP is primary (the classes are 21 vs 147, so AP is the honest
summary) and AUROC is given beside it because readers calibrate on it. 2v1 is the claim,
3v1 the positive control.

    python tailgen/experiments/make_tables.py --in output/09_hands_ad_ranking
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(REPO, "output", "09_hands_ad_ranking")
NAMES = {"inception": "Inception-V3", "clip": "CLIP ViT-B/32", "dinov2": "DINOv2-L"}
DET = {"kNN": r"$k$NN ($k=5$)", "Mahalanobis": "Mahalanobis", "LOF": "LOF", "IForest": "IForest",
       "OCSVM": "OCSVM", "PCA": "PCA recon", "ECOD": "ECOD", "COPOD": "COPOD"}


def pm(m, s=None):
    return f"{m:.3f}" if s is None else f"{m:.3f}\\,\\tiny$\\pm${s:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=DEFAULT_DIR,
                    help="Where ad_ranking.csv and probe_labels.csv live.")
    ap.add_argument("--out", default=None, help="Default: alongside the inputs.")
    args = ap.parse_args()
    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)
    ad = pd.read_csv(os.path.join(args.inp, "ad_ranking.csv"))
    pr = pd.read_csv(os.path.join(args.inp, "probe_labels.csv"))

    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\begin{tabular}{llcccc}", r"\hline",
         r" & & \multicolumn{2}{c}{\bf 2\,vs\,1 \small(wrong finger count)}"
         r" & \multicolumn{2}{c}{\bf 3\,vs\,1 \small(not a hand)} \\",
         r"\bf Representation & \bf Detector & AP & AUROC & AP & AUROC \\", r"\hline"]

    for be in ("inception", "clip", "dinov2"):
        for i, det in enumerate(DET):
            r = ad[(ad.extractor == be) & (ad.detector == det)].iloc[0]
            head = rf"\multirow{{{len(DET)}}}{{*}}{{{NAMES[be]}}}" if i == 0 else ""
            L.append(f"{head} & {DET[det]} & {pm(r.ap_2v1_mean, r.ap_2v1_std)} & {pm(r.auc_2v1_mean)} "
                     f"& {pm(r.ap_3v1_mean, r.ap_3v1_std)} & {pm(r.auc_3v1_mean)} \\\\")
        L.append(r"\hline" if be == "dinov2" else r"\cline{2-6}")

    for tag, label in (("labels", r"linear probe"), ("permuted", r"\quad permuted labels")):
        for i, be in enumerate(("inception", "clip", "dinov2")):
            a = pr[(pr.extractor == be) & (pr.pair == "2v1") & (pr.setting == tag)].iloc[0]
            b = pr[(pr.extractor == be) & (pr.pair == "3v1") & (pr.setting == tag)].iloc[0]
            head = rf"\multirow{{3}}{{*}}{{\it supervised: {label}}}" if i == 0 else ""
            L.append(f"{head} & {NAMES[be]} & {pm(a.ap)} & {pm(a.auc)} & {pm(b.ap)} & {pm(b.auc)} \\\\")
        L.append(r"\cline{2-6}" if tag == "labels" else r"\hline")

    prev2 = pr[pr.pair == "2v1"].prevalence.iloc[0]
    prev3 = pr[pr.pair == "3v1"].prevalence.iloc[0]
    n2 = int(pr[pr.pair == "2v1"].n_pos.iloc[0]); n3 = int(pr[pr.pair == "3v1"].n_pos.iloc[0])
    L += [r"\end{tabular}",
          rf"\caption{{\textbf{{No representation or detector ranks a subtly wrong hand above a "
          rf"correct one.}} Generated samples from the 128\,px ADM, hand-labelled as a correct hand "
          rf"({147}), a hand with the wrong finger count ({n2}), or not a hand ({n3}). Detectors are "
          rf"fitted on the 10{{,}}000 real reference images only and never see a label; scores are "
          rf"mean\,$\pm$\,std over five fits on random 80\% subsets of the reference. A random ranker "
          rf"scores AP\,$=$\,{prev2:.3f} for 2\,vs\,1 and {prev3:.3f} for 3\,vs\,1. The supervised probe "
          rf"(5-fold CV on the labels) is an upper bound on what the features contain, not a usable "
          rf"detector; its permuted-label row shows what the same protocol returns from noise, which at "
          rf"{n2} positives is well above chance.}}",
          r"\label{tab:detect}", r"\end{table}"]
    open(os.path.join(out, "main_detect.tex"), "w").write("\n".join(L) + "\n")
    print(f"-> {os.path.join(out, 'main_detect.tex')}  (needs \\usepackage{{multirow}})")
    print("\n".join(L))


if __name__ == "__main__":
    main()
