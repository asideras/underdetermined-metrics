"""The one-page verdict on a candidate method, drawn against the baselines.

``experiments/verticality.py`` already draws the per-scenario overviews and
prints the table. This adds the two figures that answer the only question a
method is trying to answer, without reading fifteen contour panels:

  <method>_verticality.png
      Verticality of every metric, grouped by scenario, one panel per backbone.
      The candidate is the coloured bar, the baselines are grey, and the line at
      0.5 is the underdetermined case -- one score, two different failures. A
      bar to the RIGHT of it reads contamination; to the LEFT, fidelity. The
      claim "my method separates what FD conflates" is this figure being tall
      where the grey bars are short, in every scenario at once.

  <method>_contours.png
      The candidate's own iso-contours, scenario x backbone. Vertical lines mean
      the score tracks alpha and ignores delta. This is the same ``draw`` the
      paper's plotter uses, so the panels are directly comparable with
      <scenario>_overview.png.

Run (scripts/run_method.sh does this for you)::

    python experiments/plot_method.py --in ./output/underdetermination --methods mymetric
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plot_underdetermination as P
import verticality as V

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The candidate is the only coloured bar. The baselines get a light-to-dark grey
# ramp rather than one flat grey: five identical grey bars make the legend
# useless, while a ramp stays legible without competing with the candidate.
HILITE = "#c2432d"
GREYS = ["0.80", "0.70", "0.60", "0.50", "0.40", "0.30"]


def load(inp: str) -> dict:
    grids = sorted(glob.glob(os.path.join(inp, "grid_*.csv")))
    if not grids:
        raise SystemExit(f"no grid_*.csv under {inp} -- run ./scripts/run_method.sh first")
    return {os.path.basename(p)[len("grid_"):-len(".csv")]: pd.read_csv(p) for p in grids}


def verticality_table(dfs: dict) -> pd.DataFrame:
    out = []
    for sc, df in dfs.items():
        alphas = sorted(df["alpha"].unique())
        deltas = sorted(df["delta_pct"].unique())
        if len(alphas) < 2 or len(deltas) < 2:
            continue
        t = V.verticality(df, P.metric_cols(df), alphas, deltas)
        t.insert(0, "scenario", sc)
        out.append(t)
    if not out:
        raise SystemExit("every grid is too small to differentiate")
    t = pd.concat(out, ignore_index=True)
    t["backbone"] = t.metric.str.partition("_")[0]
    t["stat"] = t.metric.str.partition("_")[2]
    return t


def bars(t: pd.DataFrame, methods: list[str], out: str, dpi: int) -> str:
    """Verticality of every metric, grouped by scenario, one panel per backbone."""
    scenarios = sorted(t.scenario.unique())
    backbones = [b for b in P.BACKBONE_ORDER if b in set(t.backbone)]
    stats = [s for s in P.METRIC_ORDER if s in set(t.stat) and s not in methods]
    stats = stats + [m for m in methods if m in set(t.stat)]   # candidate last
    w = 0.8 / max(len(stats), 1)

    fig, axes = plt.subplots(len(backbones), 1, figsize=(1.9 * len(scenarios) + 3.2,
                                                         3.5 * len(backbones)),
                             squeeze=False, sharex=True)
    x = np.arange(len(scenarios), dtype=float)
    for i, bb in enumerate(backbones):
        ax = axes[i][0]
        n_base = 0
        for j, s in enumerate(stats):
            cand = s in methods
            v = [t.loc[(t.scenario == sc) & (t.backbone == bb) & (t.stat == s),
                       "verticality"].pipe(lambda z: z.iloc[0] if len(z) else np.nan)
                 for sc in scenarios]
            if cand:
                colour = HILITE
            else:
                colour = GREYS[n_base % len(GREYS)]
                n_base += 1
            ax.bar(x + (j - (len(stats) - 1) / 2) * w, v, w * 0.92,
                   color=colour, edgecolor="black", linewidth=0.7 if cand else 0.3,
                   zorder=3 if cand else 2,
                   label=P.PRETTY_M.get(s, s) + (" (yours)" if cand else ""))
        # 0.5 is the underdetermined line: equal sensitivity to both failures.
        ax.axhline(0.5, color="black", lw=1.0, ls="--", zorder=4)
        ax.set_ylim(0, 1)
        ax.set_ylabel("verticality")
        ax.set_title(P.PRETTY_BB.get(bb, bb), fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        if i == 0:
            ax.legend(fontsize=8, ncol=3, loc="upper left", framealpha=0.92)
    fig.suptitle("Verticality: how much of a metric's variation is contamination, not fidelity\n"
                 "1 = reads $\\alpha$ alone   0.5 = underdetermined (dashed)   0 = reads $\\delta$ alone",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(out, f"{'_'.join(methods)}_verticality.png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return p


def contours(dfs: dict, methods: list[str], out: str, dpi: int) -> list[str]:
    """The candidate's own iso-contours: rows = backbone, cols = scenario."""
    paths = []
    scenarios = sorted(dfs)
    for m in methods:
        backbones = [b for b in P.BACKBONE_ORDER
                     if any(f"{b}_{m}" in d.columns for d in dfs.values())]
        if not backbones:
            continue
        fig, axes = plt.subplots(len(backbones), len(scenarios),
                                 figsize=(4.4 * len(scenarios), 3.7 * len(backbones)),
                                 squeeze=False)
        for i, bb in enumerate(backbones):
            for j, sc in enumerate(scenarios):
                ax, df, col = axes[i][j], dfs[sc], f"{bb}_{m}"
                if col not in df.columns:
                    ax.axis("off")
                    continue
                alphas = sorted(df["alpha"].unique())
                deltas = sorted(df["delta_pct"].unique())
                im = P.draw(ax, P.pivot(df, col, alphas, deltas), alphas, deltas, col,
                            n_contours=6, title=sc if i == 0 else "",
                            show_xlabel=(i == len(backbones) - 1), show_ylabel=(j == 0))
                fig.colorbar(im, ax=ax)
                if j == 0:
                    ax.annotate(P.PRETTY_BB.get(bb, bb), xy=(0, 0.5), xytext=(-0.28, 0.5),
                                xycoords="axes fraction", textcoords="axes fraction",
                                rotation=90, va="center", ha="center",
                                fontsize=11, fontweight="bold")
        fig.suptitle(f"{P.PRETTY_M.get(m, m)} -- iso-contours over the whole benchmark.  "
                     "Vertical = reads contamination alone.", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p = os.path.join(out, f"{m}_contours.png")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=os.path.join(REPO, "output", "underdetermination"))
    ap.add_argument("--out", default=None, help="Default: alongside the CSVs.")
    ap.add_argument("--methods", nargs="+", default=[],
                    help="Metric names (no backbone prefix) to highlight as the candidate.")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()
    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)

    V.register_extra_metrics(args.inp)     # labels + orientation for the new columns
    dfs = load(args.inp)
    missing = [m for m in args.methods
               if not any(c.partition("_")[2] == m for d in dfs.values()
                          for c in P.metric_cols(d))]
    if missing:
        raise SystemExit(f"no column for method(s) {missing} in {args.inp}; "
                         f"present: {sorted({c.partition('_')[2] for d in dfs.values() for c in P.metric_cols(d)})}")

    t = verticality_table(dfs)
    t.to_csv(os.path.join(out, "verticality_by_metric.csv"), index=False)

    # The headline table: candidate vs the best baseline, per scenario x backbone.
    base = t[~t.stat.isin(args.methods)]
    best = base.loc[base.groupby(["scenario", "backbone"]).verticality.idxmax()]
    head = (t[t.stat.isin(args.methods)]
            .merge(best[["scenario", "backbone", "stat", "verticality"]],
                   on=["scenario", "backbone"], suffixes=("", "_best_baseline")))
    head["gain"] = (head.verticality - head.verticality_best_baseline).round(4)
    head = head[["scenario", "backbone", "stat", "verticality",
                 "stat_best_baseline", "verticality_best_baseline", "gain"]]
    head.to_csv(os.path.join(out, "method_vs_baseline.csv"), index=False)
    print("\ncandidate vs the most vertical baseline in the same feature space\n")
    print(head.to_string(index=False))

    print(f"\n-> {bars(t, args.methods, out, args.dpi)}")
    for p in contours(dfs, args.methods, out, args.dpi):
        print(f"-> {p}")
    print(f"-> {os.path.join(out, 'method_vs_baseline.csv')}")


if __name__ == "__main__":
    main()
