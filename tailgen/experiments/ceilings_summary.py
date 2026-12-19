"""One row per scenario and extractor: the ceilings reduced to the numbers to report.

Reads ceilings.csv, which holds G and D at every degradation level, and writes
ceilings_summary.csv. The two cells the table prints are:

    G_at_0      the gap ceiling at the clean corner, G where delta_pct == 0
    D_median    the drift ceiling, the median of D over the delta window

with the mean, median and spread of each quantity beside them, so a cell can be
judged against how much it moves across levels rather than read alone.

D_median_all_levels is the same median taken over every level instead of the
window. The two differ, so whichever one the manuscript describes has to be the
one it prints.

null_median is the floor the estimator reports on two samples of the SAME
distribution. A G or D near it is not distinguishable from no separation.

    python tailgen/experiments/ceilings_summary.py
    python tailgen/experiments/ceilings_summary.py --d-window 1 4
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_underdetermination as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(REPO, "output", "05_ceilings", "elastic")


def build(df: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """One row per (scenario, backbone), in the order the paper reads them."""
    rows = []
    for sc in P.SCENARIO_ORDER:
        for bb in P.BACKBONE_ORDER:
            s = df[(df.scenario == sc) & (df.backbone == bb)]
            if s.empty:
                continue
            clean = s[s.delta_pct == 0.0]
            if len(clean) != 1:
                raise SystemExit(f"{sc}/{bb}: expected one delta_pct == 0 row, found {len(clean)}")
            window = s[s.delta_pct.between(lo, hi)].dropna(subset=["D"])
            if window.empty:
                raise SystemExit(f"{sc}/{bb}: no rows in the D window [{lo}, {hi}]")
            allD = s.dropna(subset=["D"])
            row = {
                "scenario": P.PRETTY_SC.get(sc, sc), "backbone": bb,
                "G_at_0": clean["G"].iloc[0],
                "G_mean": s["G"].mean(), "G_median": s["G"].median(), "G_std": s["G"].std(),
                "D_median": window["D"].median(),
                "D_mean": window["D"].mean(), "D_std": window["D"].std(),
                "D_n_levels": len(window),
                "D_median_all_levels": allD["D"].median(),
            }
            if "null" in s:
                row["null_median"] = s["null"].median()
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=DEFAULT_DIR, help="Where ceilings.csv lives.")
    ap.add_argument("--out", default=None, help="Default: alongside the input.")
    ap.add_argument("--csv-name", default="ceilings.csv", help="The full results to reduce.")
    ap.add_argument("--d-window", type=float, nargs=2, default=[1.0, 4.0], metavar=("LO", "HI"),
                    help="Inclusive delta_pct window the reported D is taken over.")
    ap.add_argument("--decimals", type=int, default=2,
                    help="Rounding of the printed table preview, not of the CSV.")
    args = ap.parse_args()

    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)
    src = os.path.join(args.inp, args.csv_name)
    lo, hi = args.d_window
    summary = build(pd.read_csv(src), lo, hi)

    dst = os.path.join(out, "ceilings_summary.csv")
    summary.to_csv(dst, index=False, float_format="%.6f")
    print(f"{src}\nD reported as the median over delta_pct in [{lo:g}, {hi:g}]\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n-> {dst}")

    # The table as the manuscript prints it, from G_at_0 and D_median.
    wide = summary.pivot(index="scenario", columns="backbone",
                         values=["G_at_0", "D_median"]).round(args.decimals)
    wide = wide.reindex([P.PRETTY_SC.get(s, s) for s in P.SCENARIO_ORDER])
    wide = wide.reindex(columns=pd.MultiIndex.from_product(
        [["G_at_0", "D_median"], P.BACKBONE_ORDER]))
    print(f"\nthe table, at {args.decimals} decimals:\n")
    print(wide.to_string())


if __name__ == "__main__":
    main()
