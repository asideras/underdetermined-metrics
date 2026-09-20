"""The paper's main table: the same scores, converted to RANKS.

Reads ``scores_table.csv`` -- the file ``zoo_scores_table.py`` writes -- and
does nothing but rank it. No metric is recomputed here, so the appendix table of
values and the main table of orderings cannot disagree about what was measured.

WHY RANKS. The claim is about ORDERINGS: the mean-based metrics and the tail
statistic disagree about which generator is better. A table of values makes the
reader do the sorting; ranks put the claim on the page.

DIRECTION IS PER METRIC, and getting it wrong would invert the result:

    lower is better   FD, MMD, and every A_knn column (a distance to real data)
    higher is better  precision, density, recall, coverage

Rank 1 is the best model under that metric either way. Ranks are computed WITHIN
a feature space -- an extractor changes every number in the row, so ranking
across spaces would compare the spaces rather than the models. Ties share the
lower rank, so a disagreement between two columns is a real reordering and not a
rounding artefact.

WHY CVaR_1 IS NOT A SEPARATE COLUMN. ``knn_mean`` IS CVaR at tau = 1: the same
per-sample score vector, aggregated over all of it instead of its worst 1%. A
disagreement between ``knn_mean`` and ``knn_cvar_t0.01`` therefore differs in
the AGGREGATOR and in nothing else -- not the extractor, not the scorer, not k,
not the samples.

    python tailgen/experiments/zoo_ranking_table.py
    -> <out>/ranking_table.csv, <out>/ranking_table.tex
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zoo_scores_table import (BACKBONES, PRETTY_BB, TAUS,  # noqa: E402
                              columns, report_columns, tkey)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: +1 where a LARGER value is the better model, -1 where a smaller one is.
BETTER = {"fd": -1, "mmd": -1, "precision": +1, "density": +1,
          "recall": +1, "coverage": +1, "knn_mean": -1}


def better(col: str) -> int:
    return BETTER.get("knn_mean" if col.startswith("knn_cvar") else col, -1)


def ranks_of(sub: pd.DataFrame, col: str):
    """Rank within one feature space, 1 = best. Ties share the lower rank."""
    return (-better(col) * sub[col]).rank(method="min").astype(int).to_numpy()



def build(sc: pd.DataFrame, backbones, taus) -> pd.DataFrame:
    cols = [c for c, _ in columns(taus)]
    rows = []
    for be in backbones:
        sub = sc[sc.extractor == be]
        if sub.empty:
            continue
        r = {c: ranks_of(sub, c) for c in cols}
        for i, (_, row) in enumerate(sub.reset_index(drop=True).iterrows()):
            rec = {"extractor": be, "model": row["model"], "label": row["label"]}
            for c in cols:
                rec[f"rank_{c}"] = int(r[c][i])
            rows.append(rec)
    return pd.DataFrame(rows)


def latex(rk: pd.DataFrame, backbones, tau: float, models) -> str:
    # Shared with zoo_scores_table.py, so the two tables print the same columns.
    keep = report_columns(tau)
    n = len(keep) + 1
    cap = (r"Rank of every generator under every metric (1 = best), within each "
           r"feature extractor. StyleGAN2 is one checkpoint at two truncations, "
           r"included as the calibration bar: it shows how much rank spread a "
           r"single generator produces on its own. FD and MMD are set-level "
           r"distances and MMD assumes no parametric form, yet the two agree "
           r"throughout. "
           r"Raw scores in Table~\ref{tab:zoo-scores}.")
    L = [r"\begin{table}[t]", rf"\caption{{{cap}}}", r"\label{tab:zoo-ranks}",
         r"\begin{center}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * len(keep) + "}",
         " &".join([r"\multicolumn{1}{c}{\bf Model}"]
                   + [rf"\multicolumn{{1}}{{c}}{{\bf {h}}}" for _, h in keep]),
         r"\\ \hline \\"]
    for be in backbones:
        sub = rk[rk.extractor == be]
        if sub.empty:
            continue
        L.append(rf"\multicolumn{{{n}}}{{l}}{{\bf {PRETTY_BB.get(be, be)}}} \\")
        for m in models:
            r = sub[sub.model == m]
            if r.empty:
                continue
            r = r.iloc[0]
            cells = [str(r[f"rank_{c}"]) for c, _ in keep]
            L.append(f"{r['label']} & " + " & ".join(cells) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular*}", r"\end{center}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "06_celeba_zoo"),
                    help="Directory holding scores_table.csv.")
    ap.add_argument("--out", default=None, help="Default: alongside --in.")
    ap.add_argument("--backbones", nargs="+", default=BACKBONES)
    ap.add_argument("--models", nargs="+", default=None, help="Row order.")
    ap.add_argument("--taus", type=float, nargs="+", default=TAUS,
                    help="Tail fractions to rank. All of them land in the CSV.")
    ap.add_argument("--tau", type=float, default=0.01,
                    help="The one CVaR column the main-text table prints.")
    args = ap.parse_args()
    out = args.out or args.inp

    src = os.path.join(args.inp, "scores_table.csv")
    if not os.path.exists(src):
        raise SystemExit(
            f"no scores_table.csv at {src} -- run zoo_scores_table.py first; this "
            f"script only converts its values to ranks.")
    sc = pd.read_csv(src, float_precision="round_trip")
    if f"knn_cvar_{tkey(args.tau)}" not in sc.columns:
        raise SystemExit(f"{src} has no CVaR column at tau={args.tau:g}")

    models = args.models or list(dict.fromkeys(sc["model"]))
    rk = build(sc, args.backbones, args.taus)
    rk["_o"] = rk["model"].map({m: i for i, m in enumerate(models)})
    rk = rk.sort_values(["extractor", "_o"]).drop(columns="_o").reset_index(drop=True)

    csv = os.path.join(out, "ranking_table.csv")
    tex = os.path.join(out, "ranking_table.tex")
    rk.to_csv(csv, index=False)
    open(tex, "w").write(latex(rk, args.backbones, args.tau, models))

    rank_cols = [c for c in rk.columns if c.startswith("rank_")]
    for be in args.backbones:
        s = rk[rk.extractor == be]
        if not s.empty:
            print(f"\n[{be}]  1 = best")
            print(s[["label"] + rank_cols].to_string(index=False))
    print(f"\n{len(rk)} rows -> {csv}\n           -> {tex}", flush=True)


if __name__ == "__main__":
    main()
