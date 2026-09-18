"""The paper's table: every metric's RANKING of the zoo, in every feature space.

WHY RANKS AND NOT VALUES. The claim is about ORDERINGS -- that the mean-based
metrics and the tail statistic disagree about which generator is better. A table
of raw values makes the reader do the sorting; a table of ranks puts the claim on
the page. The values are carried alongside so nothing has to be taken on trust.

WHAT IS IN IT

  rows     one per (extractor, model)
  columns  rank_<metric> for FD, MMD, precision, recall, density, coverage,
           the A_knn mean, and CVaR at tau = 0.01 -- plus the value each rank
           came from, as <metric>.

Rank 1 is always the BEST model under that metric, whichever direction the
metric runs: FD and MMD are smaller-is-better, precision/recall/density/coverage
larger-is-better, and the A_knn statistics smaller-is-better. Ties share the
lower rank, which is what makes a disagreement between two columns a real
reordering rather than a rounding artefact.

WHY CVaR_1 IS NOT A SEPARATE COLUMN. ``knn_mean`` IS CVaR at tau = 1: the same
per-sample score vector, aggregated over all of it instead of its worst 1%. It
sits in the table as the tightest control the claim has -- a disagreement
between ``rank_knn_mean`` and ``rank_knn_cvar_t0.01`` differs in the AGGREGATOR
and in nothing else. Not the extractor, not the scorer, not k, not the samples.

    python tailgen/experiments/zoo_ranking_table.py
    -> <out>/ranking_table.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latex_zoo import better                      # noqa: E402  the rank direction
from score_zoo import tkey                        # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Column order, and the order the paper reads them in: the two set-level
#: distances, the four manifold statistics, then the aggregation pair.
BASE = ["fd", "mmd", "precision", "recall", "density", "coverage"]
BACKBONES = ["inception", "clip", "dinov2"]


def build(df: pd.DataFrame, backbones, tau: float) -> pd.DataFrame:
    tail = f"knn_cvar_{tkey(tau)}"
    metrics = [m for m in BASE if m in df.columns] + ["knn_mean", tail]
    rows = []
    for be in backbones:
        sub = df[df.backbone == be]
        if sub.empty:
            continue
        # Ranks are computed WITHIN a feature space: an extractor changes every
        # number in the row, so ranking across spaces would compare the spaces
        # rather than the models.
        r = {m: (-better(m) * sub[m]).rank(method="min").astype(int).to_numpy()
             for m in metrics}
        for i, (_, row) in enumerate(sub.iterrows()):
            rec = {"extractor": be, "model": row["model"], "label": row.get("label", "")}
            for m in metrics:
                rec[f"rank_{m}"] = int(r[m][i])
                rec[m] = float(row[m])
            rows.append(rec)
    out = pd.DataFrame(rows)
    return out.sort_values(["extractor", f"rank_{tail}"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "06_celeba_zoo"),
                    help="A zoo output directory holding metrics.csv.")
    ap.add_argument("--out", default=None, help="Default: alongside --in.")
    ap.add_argument("--backbones", nargs="+", default=BACKBONES)
    ap.add_argument("--tau", type=float, default=0.01,
                    help="The tail fraction the paper reports.")
    args = ap.parse_args()
    out = args.out or args.inp

    src = os.path.join(args.inp, "metrics.csv")
    if not os.path.exists(src):
        raise SystemExit(f"no metrics.csv at {src} -- run the zoo's stage first")
    df = pd.read_csv(src, float_precision="round_trip")

    tail = f"knn_cvar_{tkey(args.tau)}"
    missing = [c for c in BASE + ["knn_mean", tail] if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{src} has no {missing} column(s). If 'mmd' is among them the table "
            f"predates the metric -- rerun scoring with FORCE=1.")

    t = build(df, args.backbones, args.tau)
    dst = os.path.join(out, "ranking_table.csv")
    t.to_csv(dst, index=False)

    rank_cols = [c for c in t.columns if c.startswith("rank_")]
    for be in args.backbones:
        s = t[t.extractor == be]
        if s.empty:
            continue
        print(f"\n[{be}]  1 = best")
        print(s[["model"] + rank_cols].to_string(index=False))
    print(f"\n{len(t)} rows -> {dst}", flush=True)


if __name__ == "__main__":
    main()
