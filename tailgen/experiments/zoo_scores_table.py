"""The zoo's raw scores: every metric, every extractor, one row per model.

This is the APPENDIX table. It is the first of a pair --
``zoo_ranking_table.py`` reads the CSV this writes and converts the values to
ranks, so the two tables cannot disagree about what was measured: there is one
computation of the numbers and one file they both come from.

    metrics.csv  ->  scores_table.csv  ->  ranking_table.csv
                     (this script)        (zoo_ranking_table.py)

WHAT IS IN IT. FD and MMD (the set-level distances), precision / density /
recall / coverage (the manifold statistics), and the A_knn aggregations: the
mean, which IS CVaR at tau = 1, and CVaR at each reported tail fraction. Every
A_knn column is divided by the reference set's own leave-one-out tail, so 1.0
reads as "as unlike the reference set as the reference set's own worst tau".

    python tailgen/experiments/zoo_scores_table.py
    -> <out>/scores_table.csv  (every tau)
    -> <out>/scores_table.tex  (the reported tau only)
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Column order, and the order the paper reads them in.
BASE = ["fd", "mmd", "precision", "density", "recall", "coverage"]
TAUS = [0.01, 0.02, 0.05, 0.10]
BACKBONES = ["inception", "clip", "dinov2"]

#: How each extractor and model is named on the page.
PRETTY_BB = {"inception": "Inception-V3", "clip": "CLIP ViT-B/32",
             "dinov2": "DINOv2 ViT-L/14"}
PRETTY_M = {"fd": "FD", "mmd": "MMD", "precision": "Precision",
            "density": "Density", "recall": "Recall", "coverage": "Coverage",
            "knn_mean": r"$A_{knn}$ mean"}
#: The sampler note belongs in the caption, not in a column of a wide table.
SHORT = {"stylegan2-psi0.7": r"StyleGAN2 $\psi$=0.7",
         "stylegan2-psi1": r"StyleGAN2 $\psi$=1",
         "ddpm-celebahq": "DDPM", "ldm-celebahq": "LDM"}


def tkey(t: float) -> str:
    return f"t{t:.2f}"


def columns(taus) -> list:
    """(csv column, printed header) -- everything that goes in the CSVs.

    The CSVs carry every tail fraction and the A_knn mean; the PRINTED tables
    carry only what the paper reports. See :func:`report_columns`.
    """
    return ([(m, PRETTY_M[m]) for m in BASE]
            + [("knn_mean", PRETTY_M["knn_mean"])]
            + [(f"knn_cvar_{tkey(t)}", rf"CVaR$_{{{t:g}}}$") for t in taus])


def report_columns(tau: float) -> list:
    """The columns BOTH LaTeX tables print, in order.

    One definition rather than two, so the appendix table is exactly the main
    table's columns with values in place of ranks -- a reader can put them side
    by side and read down. One tail fraction only: the others are in the CSVs
    for anyone who wants them, but a second CVaR column on the page invites the
    reader to compare taus, which is not the claim.
    """
    return ([(m, PRETTY_M[m]) for m in BASE]
            + [(f"knn_cvar_{tkey(tau)}", rf"CVaR$_{{{tau:g}}}$")])


def short_label(model: str, fallback: str) -> str:
    return SHORT.get(model, fallback)


def build(df: pd.DataFrame, backbones, taus) -> pd.DataFrame:
    cols = columns(taus)
    rows = []
    for be in backbones:
        sub = df[df.backbone == be]
        for _, r in sub.iterrows():
            rec = {"extractor": be, "model": r["model"],
                   "label": short_label(r["model"], r.get("label", r["model"]))}
            for c, _ in cols:
                rec[c] = float(r[c])
            rows.append(rec)
    return pd.DataFrame(rows)


def latex(t: pd.DataFrame, backbones, tau: float, models) -> str:
    cols = report_columns(tau)
    n = len(cols) + 1
    L = [r"\begin{table}[t]",
         r"\caption{Raw scores behind Table~\ref{tab:zoo-ranks}: every metric in "
         r"every feature space, for four generators trained on CelebA-HQ. "
         r"StyleGAN2 is one checkpoint at two truncations. Lower is better for FD, "
         r"MMD and every $A_{knn}$ column; higher for precision, density, recall "
         r"and coverage. The $A_{knn}$ columns are divided by the reference set's "
         r"own leave-one-out tail, so $1.0$ means ``as unlike the reference set as "
         r"the reference set's own worst $\tau$''.}",
         r"\label{tab:zoo-scores}",
         r"\begin{center}",
         r"\scriptsize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * len(cols) + "}",
         " &".join([r"\multicolumn{1}{c}{\bf Model}"]
                   + [rf"\multicolumn{{1}}{{c}}{{\bf {h}}}" for _, h in cols]),
         r"\\ \hline \\"]
    for be in backbones:
        sub = t[t.extractor == be]
        if sub.empty:
            continue
        L.append(rf"\multicolumn{{{n}}}{{l}}{{\bf {PRETTY_BB.get(be, be)}}} \\")
        for m in models:
            r = sub[sub.model == m]
            if r.empty:
                continue
            r = r.iloc[0]
            vals = [f"{r[c]:.3f}" for c, _ in cols]
            L.append(f"{r['label']} & " + " & ".join(vals) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular*}", r"\end{center}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "06_celeba_zoo"),
                    help="A zoo output directory holding metrics.csv.")
    ap.add_argument("--out", default=None, help="Default: alongside --in.")
    ap.add_argument("--backbones", nargs="+", default=BACKBONES)
    ap.add_argument("--models", nargs="+", default=None,
                    help="Row order. Default: the order metrics.csv holds.")
    ap.add_argument("--taus", type=float, nargs="+", default=TAUS,
                    help="Tail fractions written to the CSV.")
    ap.add_argument("--tau", type=float, default=0.01,
                    help="The one CVaR column the LaTeX table prints.")
    args = ap.parse_args()
    out = args.out or args.inp

    src = os.path.join(args.inp, "metrics.csv")
    if not os.path.exists(src):
        raise SystemExit(f"no metrics.csv at {src} -- run the zoo's stage first")
    df = pd.read_csv(src, float_precision="round_trip")

    missing = [c for c, _ in columns(args.taus) if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{src} has no {missing} column(s). If 'mmd' is among them the table "
            f"predates the metric -- rerun scoring with FORCE=1.")

    models = args.models or list(dict.fromkeys(df["model"]))
    t = build(df, args.backbones, args.taus)
    # Row order is the paper's, not the CSV's accident of iteration.
    t["_o"] = t["model"].map({m: i for i, m in enumerate(models)})
    t = t.sort_values(["extractor", "_o"]).drop(columns="_o").reset_index(drop=True)

    csv = os.path.join(out, "scores_table.csv")
    tex = os.path.join(out, "scores_table.tex")
    t.to_csv(csv, index=False)
    open(tex, "w").write(latex(t, args.backbones, args.tau, models))
    print(t.to_string(index=False))
    print(f"\n{len(t)} rows -> {csv}\n           -> {tex}", flush=True)


if __name__ == "__main__":
    main()
