"""Figures for the mean-vs-tail aggregation experiment.

  aggregation_2x2.png   Figure A. Rows = scenario, columns = fd | knn_mean |
                        knn_tail(tau). Iso-contours over the (alpha, delta)
                        grid, drawn with plot_underdetermination's own ``draw``
                        so the panels are directly comparable with the main
                        contour figure.

  aggregation_tau.png   Figure B. The exchange rate against tau, log x, one line
                        per scenario. Shows the effect is a regime, not a single
                        tuned number, and that the two scenarios respond
                        differently -- which is the whole claim.

  slope_table.csv       (scenario x {fd, knn_mean, knn_tail}) contour
  slope_by_tau.csv      orientation, and the same quantity per tau.

THE CONTOUR NUMBER IS FIGURE 2'S, NOT A NEW ONE. It is computed by calling
``plot_exchange_rate.exchange_rates`` directly rather than by reimplementing it,
so the two figures cannot drift apart. Its definition, which that figure leaves
implicit and which the caption here states:

    rate = median over grid cells of |d delta / d alpha|_M
         = median | -(dM/dalpha) / (dM/ddelta) |,  by central differences on the
           raw metric surface, times 0.01

The median because the ratio is heavy-tailed wherever dM/ddelta crosses zero;
the 0.01 because one point of alpha is 0.01, so the UNIT is percent-of-image-
width of degradation per PERCENTAGE POINT of contamination. Larger = steeper
contours = the metric reads contamination and ignores degradation. The dashed
line at 0.5 is the sweep's own aspect ratio: 5 points of delta span the same
fraction of the grid as 10 points of alpha, so 0.5 is the even trade.

    python tailgen/experiments/plot_aggregation_2x2.py --in ./output/aggregation_2x2
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plot_underdetermination as P
import plot_exchange_rate as X

#: One colour per SCENARIO for Figure B. Deliberately not plot_exchange_rate's
#: PALETTE, which is one colour per METRIC: the two are indexed by different
#: things, and sharing the list meant that inserting a metric renumbered the
#: scenarios and repainted this figure without a single number changing.
SCENARIO_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
from aggregation_2x2 import BACKBONE, DEFAULT_TAUS, SCENARIOS, tkey

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RATE_DEF = ("median over cells of |d delta/d alpha|_M = |-(dM/dalpha)/(dM/ddelta)|, "
            "central differences on the raw surface, in % of image width per "
            "percentage point of contamination")
TITLE = {"fd": "FD", "knn_mean": r"$A_{knn}$, mean aggregation",
         "knn_tail": r"$A_{knn}$, tail aggregation  (CVaR$_\tau$)"}
# ONE colormap for the whole experiment, and white contour lines throughout --
# magma. Varying the map by column would mark the candidate, but it also invites
# the reader to attribute a difference between the panels to the palette; the
# claim here is that the ONLY difference between the two columns is the
# aggregator, so everything else, palette included, is held fixed. The contours
# carry the values.
#
# Magma rather than the main figure's viridis, so this experiment reads as its
# own figure rather than as another panel of that one. It is perceptually
# uniform and colourblind-safe on the same footing; the halo behind the white
# contours is what keeps them legible against its near-white top end.
CONTOUR = {"fd": "white", "knn_mean": "white", "knn_tail": "white"}
CMAP = {"fd": "magma", "knn_mean": "magma", "knn_tail": "magma"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "04_aggregation"))
    ap.add_argument("--out", default=None, help="Default: alongside --in.")
    ap.add_argument("--tau", type=float, default=0.10,
                    help="The tau drawn in Figure A. Default 0.10 -- the top of the "
                         "alpha sweep, and the tail fraction sweep_grid.py's --score-q "
                         "already uses. Figure B is the argument that it is not tuned.")
    ap.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--backbone", default=BACKBONE,
                    help="Which backbone's columns to draw. Must match the --backbone "
                         "the grid in --in was written with.")
    ap.add_argument("--suffix", default="",
                    help="Appended to the figure filenames. A second "
                         "backbone's 2x2 is a DIFFERENT figure, not a redraw of this "
                         "one, so it needs its own file rather than to overwrite it.")
    ap.add_argument("--with-fd", action="store_true",
                    help="Add an FD column to Figure A. Off: FD is already the first "
                         "panel of the main-text figure and the numbers here are joined "
                         "from that same sweep, so the column would be a repeat.")
    ap.add_argument("--cmap", default=None,
                    help="Colormap for every panel. Default magma.")
    ap.add_argument("--contour-color", default=None,
                    help="Override the per-column contour colour (default: white for "
                         "the mean column, matching the main figure, and an accent for "
                         "the tail column).")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    bb = args.backbone
    args.out = args.out or args.inp
    os.makedirs(args.out, exist_ok=True)

    tail_col = f"knn_tail_{tkey(args.tau)}"
    stats = ["fd", "knn_mean", tail_col]

    # ---- the numbers, by Figure 2's own estimator ----
    t = X.exchange_rates(args.inp, args.scenarios, [bb], stats)
    t["definition"] = RATE_DEF
    t["units"] = "%width per point of alpha"
    t.to_csv(os.path.join(args.inp, f"slope_table{args.suffix}.csv"), index=False)

    by_tau = X.exchange_rates(args.inp, args.scenarios, [bb],
                              ["fd", "knn_mean"] + [f"knn_tail_{tkey(x)}"
                                                    for x in args.taus])
    by_tau["definition"] = RATE_DEF
    by_tau.to_csv(os.path.join(args.inp, f"slope_by_tau{args.suffix}.csv"), index=False)

    tab = t.pivot_table(index="scenario", columns="stat", values="rate").reindex(
        index=[s for s in args.scenarios], columns=stats)
    tab.columns = ["fd", "knn_mean", f"knn_tail (tau={args.tau:g})"]
    print(f"\ncontour orientation |d delta/d alpha|  ({RATE_DEF})\n")
    print(tab.round(3).to_string())

    # ---- Figure A: the 2x2. FD is NOT a column here -- it is already in the
    # main-text figure, and repeating it costs a panel to say nothing new. It
    # stays in slope_table.csv as the reference number, and --with-fd puts the
    # column back.
    cols = (["fd"] if args.with_fd else []) + ["knn_mean", tail_col]
    nrow, ncol = len(args.scenarios), len(cols)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow),
                             squeeze=False)
    for i, sc in enumerate(args.scenarios):
        df = pd.read_csv(os.path.join(args.inp, f"grid_{sc}.csv"))
        alphas = sorted(df.alpha.unique())
        deltas = sorted(df.delta_pct.unique())
        for j, m in enumerate(cols):
            ax, c = axes[i][j], f"{bb}_{m}"
            base = "knn_tail" if m.startswith("knn_tail") else m
            r = t.loc[(t.scenario == sc) & (t.stat == m), "rate"]
            # The metric heads the column and the rate sits under every panel,
            # because unlike the main figure the number differs by ROW here --
            # the asymmetry between the rows IS the result.
            title = (f"{TITLE[base]}\n" if i == 0 else "") + (
                rf"$|d\delta/d\alpha| = ${r.iloc[0]:.3g}" if len(r) else "")
            # n_contours=6 and the bare alpha/delta symbols are the main figure's
            # settings, not the overviews' -- this panel is read beside it.
            im = P.draw(ax, P.pivot(df, c, alphas, deltas), alphas, deltas, c,
                        n_contours=6, title=title,
                        show_xlabel=(i == nrow - 1), show_ylabel=(j == 0),
                        cmap=args.cmap or CMAP[base],
                        contour_color=args.contour_color or CONTOUR[base])
            if i == nrow - 1:
                ax.set_xlabel(r"$\alpha$", fontsize=15, labelpad=1)
            if j == 0:
                ax.set_ylabel(r"$\delta$", fontsize=15, labelpad=1, rotation=0,
                              va="center", ha="right")
            fig.colorbar(im, ax=ax)
            if j == 0:
                # Extractor over scenario, rotated into the left margin: the
                # main-text figure's row label, verbatim, so the two figures key
                # to each other without the reader re-learning the layout.
                ax.annotate(f"{P.PRETTY_BB.get(bb, bb)}\n"
                            f"{P.PRETTY_SC.get(sc, sc)}",
                            xy=(0, 0.5), xytext=(-0.26, 0.5),
                            xycoords="axes fraction", textcoords="axes fraction",
                            rotation=90, va="center", ha="center",
                            fontsize=12, fontweight="bold")
    fig.tight_layout()
    a_path = os.path.join(args.out, f"aggregation_2x2{args.suffix}.png")
    fig.savefig(a_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ---- Figure B: the tau sweep ----
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    # alpha is swept over (0, 0.1], so "tau = alpha" is a BAND, not a line: the
    # shading is where the tail budget matches the contamination actually present.
    ax.axvspan(0.01, 0.10, color="0.88", zorder=0)
    ax.text(0.032, 0.02, r"$\tau=\alpha$", fontsize=8, color="0.35",
            ha="center", transform=ax.get_xaxis_transform())
    # Cycle the palette rather than naming two entries: zip() against a
    # two-element list silently DROPS a third scenario from the figure.
    for sc, colour in zip(args.scenarios,
                          [SCENARIO_PALETTE[i % len(SCENARIO_PALETTE)]
                           for i in range(len(args.scenarios))]):
        v = [by_tau.loc[(by_tau.scenario == sc)
                        & (by_tau.stat == f"knn_tail_{tkey(x)}"), "rate"]
             .pipe(lambda z: z.iloc[0] if len(z) else np.nan) for x in args.taus]
        # HOLLOW MARKERS ARE A WARNING, not decoration. The rate is a ratio whose
        # DENOMINATOR is dM/ddelta, and a perfectly vertical contour is exactly
        # dM/ddelta = 0, so the estimator blows up in the regime it is meant to
        # reward. frac_trading -- the share of cells where the two failures
        # genuinely trade (opposite signs) -- is the tell: at 0.5 the sign is a
        # coin flip and the magnitude is noise around a vertical contour. Read
        # points below 0.7 as "vertical", not as a number.
        ft = [by_tau.loc[(by_tau.scenario == sc)
                         & (by_tau.stat == f"knn_tail_{tkey(x)}"), "frac_trading"]
              .pipe(lambda z: z.iloc[0] if len(z) else np.nan) for x in args.taus]
        ax.plot(args.taus, v, "-", color=colour, lw=1.8,
                label=f"{P.PRETTY_SC.get(sc, sc)}  (tail)")
        for x, y, f in zip(args.taus, v, ft):
            ax.plot([x], [y], "o", ms=4.5, color=colour,
                    mfc=colour if f >= 0.7 else "white", mew=1.3)
        m = by_tau.loc[(by_tau.scenario == sc) & (by_tau.stat == "knn_mean"), "rate"]
        if len(m):
            # tau = 1 IS the mean, so the dashed line must meet the curve there.
            ax.axhline(m.iloc[0], color=colour, lw=1.0, ls="--", alpha=0.8,
                       label=f"{P.PRETTY_SC.get(sc, sc)}  (mean)")
    ax.axhline(0.5, color="black", lw=0.9, ls=":", zorder=4)
    ax.text(0.011, 0.5, "even trade", fontsize=7, va="bottom", color="0.3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"tail fraction  $\tau$")
    ax.set_ylabel(r"$|d\delta/d\alpha|_{M}$")
    ax.set_title("Steeper contours are read as contamination", fontsize=9,
                 fontweight="bold")
    ax.text(0.5, -0.34, "hollow marker: the contour is vertical enough that "
            + r"$dM/d\delta \approx 0$ and the ratio is estimator noise",
            fontsize=6.5, color="0.35", ha="center", transform=ax.transAxes)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    b_path = os.path.join(args.out, f"aggregation_tau{args.suffix}.png")
    fig.savefig(b_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"\n-> {a_path}\n-> {b_path}\n"
          f"-> {os.path.join(args.inp, f'slope_table{args.suffix}.csv')}\n"
          f"-> {os.path.join(args.inp, f'slope_by_tau{args.suffix}.csv')}")


if __name__ == "__main__":
    main()
