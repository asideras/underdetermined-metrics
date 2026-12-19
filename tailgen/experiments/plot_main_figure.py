"""The main-text figure: DINOv2, five standard metrics x two scenarios.

2 rows (ood-scenes, attribute-bald) x 5 columns (FD, Precision, Density,
Recall, Coverage). Same ``draw`` as the paper's plotter, stripped of the
suptitle and outer padding; per-panel labelling matches the overviews.

    python tailgen/experiments/plot_main_figure.py --in ./output/underdetermination
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_underdetermination as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENARIOS = ["ood-faces", "attribute-bald"]
BACKBONE = "dinov2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "02_underdetermination", "elastic"))
    ap.add_argument("--out", default=None,
                    help="Default: <in>/main_<backbone>_<rows>x<cols>.png -- the shape "
                         "is part of the name, so it is derived rather than typed.")
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    metrics = P.METRIC_ORDER
    nrow, ncol = len(args.scenarios), len(metrics)
    out = args.out or os.path.join(
        args.inp, f"main_{args.backbone}_{nrow}x{ncol}.png")
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for i, sc in enumerate(args.scenarios):
        df = pd.read_csv(os.path.join(args.inp, f"grid_{sc}.csv"))
        alphas = sorted(df["alpha"].unique())
        deltas = sorted(df["delta_pct"].unique())
        for j, m in enumerate(metrics):
            ax, c = axes[i][j], f"{args.backbone}_{m}"
            # Same table-style labelling as <scenario>_overview.png: the metric
            # heads the column, the row label carries extractor + scenario.
            title = f"{P.PRETTY_M.get(m, m)}\n({P.arrow_for(c)})" if i == 0 else ""
            # Bare symbols, set larger: the axes' meaning is in the caption, and
            # the panel only needs to say which axis is which.
            im = P.draw(ax, P.pivot(df, c, alphas, deltas), alphas, deltas, c,
                        n_contours=6, title=title,
                        show_xlabel=(i == nrow - 1), show_ylabel=(j == 0))
            if i == nrow - 1:
                ax.set_xlabel(r"$\alpha$", fontsize=15, labelpad=1)
            if j == 0:
                ax.set_ylabel(r"$\delta$", fontsize=15, labelpad=1, rotation=0,
                              va="center", ha="right")
            fig.colorbar(im, ax=ax)
            if j == 0:
                ax.annotate(f"{P.PRETTY_BB.get(args.backbone, args.backbone)}\n{P.PRETTY_SC.get(sc, sc)}",
                            xy=(0, 0.5), xytext=(-0.26, 0.5),
                            xycoords="axes fraction", textcoords="axes fraction",
                            rotation=90, va="center", ha="center",
                            fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
