"""The zoo's LaTeX tables.

TWO TABLES

  rank table     every model's RANK under every metric, grouped by feature
                 extractor. The paper's claim is about ORDERINGS, and a table of
                 values makes the reader do the sorting; ranks put the claim on
                 the page.
  metrics table  the same models' raw values, for the appendix.

STYLE. The default is the plainest thing that works without extra packages:
``\\hline`` rules, ``{\\bf ...}`` headers, a ``center`` environment, and the
``\\caption`` BEFORE the tabular, so the tables drop into a class that does not
load ``booktabs``. Both are set in ``tabular*`` at ``\\textwidth`` so they fill
the text block instead of floating in the middle of the page. ``--booktabs``
switches to booktabs rules where the class does load it.

Run::

    python tailgen/experiments/latex_zoo.py --out-dir figures \\
        --models stylegan2-psi0.7 stylegan2-psi1 stylegan2-psi1.1 \\
                 ddpm-celebahq ldm-celebahq
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_zoo import get_spec
from score_zoo import BETTER, REPORT_TAUS

BACKBONE_TEX = {"inception": "Inception-V3", "clip": "CLIP ViT-B/32",
                "dinov2": "DINOv2-L"}

#: The statistics an inversion may be defined against. See the module docstring.
BASE = ("precision", "density")


def tkey(t: float) -> str:
    return f"t{t:.2f}"


def columns(taus, with_mean: bool = True) -> list:
    """(header, key, decimals, is_tail) for every column, in table order.

    COLUMN ORDER IS THE ARGUMENT. FD first, as the single number the field
    quotes. Then the two FIDELITY statistics adjacent -- precision and density,
    the only ones a flag can be raised against -- then the two DIVERSITY ones,
    recall and coverage, which are real-side and cannot. Then the two
    aggregations of our own per-sample score, mean and CVaR, last and adjacent,
    so the pair a reader is asked to compare sits side by side.

    This deliberately breaks the usual precision/recall and density/coverage
    pairing of the literature. Those pairings group a statistic with its
    diversity counterpart; this table groups by WHAT IS BEING MEASURED, because
    the claim is about fidelity and the fidelity columns have to be read
    together.
    """
    cols = [("FD", "fd", 1, False),
            ("MMD", "mmd", 3, False),
            ("Precision", "precision", 3, False),
            ("Density", "density", 3, False),
            ("Recall", "recall", 3, False),
            ("Coverage", "coverage", 3, False)]
    # The A_knn mean is CVaR at tau = 1, so it is the tightest control the table
    # can carry: it differs from the CVaR column in the aggregator ALONE. It is
    # dropped from the main table for compactness and kept in the tau ablation,
    # where tau = 1 sits at the end of the sweep and makes the same point.
    if with_mean:
        cols.append((r"$A_{knn}$ mean", "knn_mean", 3, True))
    cols += [(rf"CVaR$_{{{t:g}}}$", f"knn_cvar_{tkey(t)}", 3, True) for t in taus]
    return cols


def better(k: str) -> int:
    """+1 if a larger value is a better model, -1 if a smaller one is."""
    return BETTER.get("knn_mean" if k.startswith("knn_cvar") else k, -1)


def ranks_of(sub: pd.DataFrame, key: str) -> np.ndarray:
    """Rank within one feature space, 1 = best. Ties share the lower rank."""
    return (-better(key) * sub[key]).rank(method="min").astype(int).to_numpy()



def _grid(df, args, st, cell_fn, cap, label):
    """Shared frame: one block per feature space, one row per model."""
    cols = columns(args.taus, not args.no_mean)
    ncol = 1 + len(cols)
    body = [r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"
            + "r" * len(cols) + "}"]
    body += st.head(["Model"] + [h for h, _, _, _ in cols])
    for b in args.backbones:
        sub = df[df["backbone"] == b]
        if not len(sub):
            continue
        body.append(rf"\multicolumn{{{ncol}}}{{l}}{{\bf {BACKBONE_TEX.get(b, b)}}} \\")
        for line in cell_fn(sub, cols):
            body.append(line)
        body.append(st.mid())
    body[-1] = st.bot()
    body.append(r"\end{tabular*}")
    return st.wrap(body, cap, label, r"\footnotesize")


def rank_table(df: pd.DataFrame, args, st: Style) -> str:
    def rows(sub, cols):
        rk = {k: ranks_of(sub, k) for _, k, _, _ in cols}
        out = []
        for i, m in enumerate(sub["model"].to_numpy()):
            cells = [str(rk[k][i]) for _, k, _, _ in cols]
            out.append(f"{get_spec(m).label} & " + " & ".join(cells) + r" \\")
        return out

    cap = (r"Rank of every generator under every metric (1 = best), within each "
           r"feature extractor. The $A_{knn}$ mean and the CVaR columns aggregate "
           r"the {\em same} per-sample score, so a disagreement between those two "
           r"is attributable to the aggregator alone.")
    return _grid(df, args, st, rows, cap, "tab:zoo-ranks")


def metrics_table(df: pd.DataFrame, args, st: Style) -> str:
    def rows(sub, cols):
        # Best WITHIN a block: an FD in Inception space and one in DINOv2 space
        # are not on a common scale, so a global best would be meaningless.
        best = {k: sub["model"].to_numpy()[
            int(np.argmax(better(k) * sub[k].to_numpy(dtype=float)))]
            for _, k, _, _ in cols}
        out = []
        for _, r in sub.iterrows():
            cells = []
            for _, k, p, _ in cols:
                v = f"{float(r[k]):.{p}f}"
                cells.append(rf"{{\bf {v}}}" if r["model"] == best[k] else v)
            out.append(f"{get_spec(r['model']).label} & " + " & ".join(cells) + r" \\")
        return out

    n, nref = int(df["n"].iloc[0]), int(df["n_ref"].iloc[0])
    cap = (rf"Full results: {n} samples per generator against a fixed {nref}-image "
           rf"{args.ref_name} reference set. FD and precision/recall/density/"
           rf"coverage are the established answers; the last columns are "
           rf"CVaR$_\tau$ of the same per-sample anomaly score whose mean is the "
           rf"$A_{{knn}}$ mean column, so they differ from it only in aggregation. "
           rf"$A_{{knn}}$ columns are divided by the reference set's own "
           rf"leave-one-out tail, so $1.0$ means ``as unlike the reference set as "
           rf"the reference set's own worst $\tau$''. Lower is better for FD and "
           rf"for every $A_{{knn}}$ column, higher for P/R/D/C.")
    return _grid(df, args, st, rows, cap, "tab:zoo-metrics")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--metrics", default=None)
    p.add_argument("--models", nargs="+", default=None,
                   help="Models to report, in this order. Default: all of them.")
    p.add_argument("--backbones", nargs="+", default=["inception", "clip", "dinov2"])
    p.add_argument("--taus", type=float, nargs="+", default=[0.05],
                   help="CVaR columns. ONE tau by default: measured over the full "
                        "roster the taus almost never disagree, so extra columns "
                        "repeat one result rather than adding to it. Pass "
                        "0.01 0.02 0.05 0.1 to produce the tau ablation table.")
    p.add_argument("--no-mean", action="store_true",
                   help="Drop the $A_{knn}$ mean column. It is CVaR at tau=1 and "
                        "the tightest available control -- keep it somewhere.")
    p.add_argument("--booktabs", action="store_true",
                   help="Use booktabs rules instead of plain \\hline rules.")
    p.add_argument("--out", default=os.path.join(REPO, "output", "06_celeba_zoo"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--ref-name", default=r"CelebA-HQ $256^2$",
                   help="The reference set as the caption names it.")
    args = p.parse_args()

    st = Style(args.booktabs)
    df = pd.read_csv(args.metrics or os.path.join(args.out, "metrics.csv"),
                     float_precision="round_trip")
    if args.models:
        missing = [m for m in args.models if m not in set(df["model"])]
        if missing:
            raise SystemExit(f"[latex] not in metrics.csv: {missing}")
        df = df[df["model"].isin(args.models)].copy()
        # Report in the order the caller gave rather than alphabetically: the psi
        # sequence only reads as a sequence if it stays in order.
        df["_o"] = df["model"].map({m: i for i, m in enumerate(args.models)})
        df = df.sort_values(["backbone", "_o"]).drop(columns="_o")

    t_rank, t_met = rank_table(df, args, st), metrics_table(df, args, st)
    print(t_rank); print(); print(t_met)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        for name, b in (("zoo_ranks.tex", t_rank), ("zoo_metrics.tex", t_met)):
            with open(os.path.join(args.out_dir, name), "w") as fh:
                fh.write(b + "\n")
            print(f"% -> {os.path.join(args.out_dir, name)}", file=sys.stderr)


if __name__ == "__main__":
    main()
