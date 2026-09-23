"""The appendix contour figure: A_knn pooled at several tail fractions.

Rows = scenario, columns = mean | top 15% | top 10% | top 5%. Every panel draws
the RAW pooled score, not the reference-calibrated ratio, so the figure needs no
explanation of a normalisation. The ratio only divided each panel by one
constant, so the contours are the same either way.

Reads a per-backbone grid written by aggregation_2x2.py with 0.15 among its
--taus (output/04_aggregation/_dinov2).

    python tailgen/experiments/plot_aggregation_contours.py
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
from aggregation_2x2 import tkey

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "04_aggregation", "_dinov2"))
    ap.add_argument("--out", default=os.path.join(REPO, "figures",
                                                  "aggregation_dinov2_2x4.png"))
    ap.add_argument("--backbone", default="dinov2")
    ap.add_argument("--scenarios", nargs="+", default=["ood-faces", "attribute-bald"])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.15, 0.10, 0.05])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    bb = args.backbone

    cols = [(f"{bb}_knn_mean_raw", "mean")] + [
        (f"{bb}_knn_tail_raw_{tkey(t)}",
         f"tail mean, top {100 * t:g}%" if i == 0 else f"top {100 * t:g}%")
        for i, t in enumerate(args.taus)]
    nrow, ncol = len(args.scenarios), len(cols)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow),
                             squeeze=False)
    for i, sc in enumerate(args.scenarios):
        df = pd.read_csv(os.path.join(args.inp, f"grid_{sc}.csv"))
        alphas = sorted(df.alpha.unique())
        deltas = sorted(df.delta_pct.unique())
        for j, (c, name) in enumerate(cols):
            ax = axes[i][j]
            im = P.draw(ax, P.pivot(df, c, alphas, deltas), alphas, deltas, c,
                        n_contours=6,
                        title=f"{name}\n(lower = better)" if i == 0 else "",
                        show_xlabel=False, show_ylabel=False, cmap="magma",
                        contour_color="white")
            if i == nrow - 1:
                ax.set_xlabel(r"$\alpha$", fontsize=15, labelpad=1)
            if j == 0:
                ax.set_ylabel(r"$\delta$", fontsize=15, labelpad=1, rotation=0,
                              va="center", ha="right")
                ax.annotate(f"{P.PRETTY_BB.get(bb, bb)}\n{P.PRETTY_SC.get(sc, sc)}",
                            xy=(0, 0.5), xytext=(-0.26, 0.5),
                            xycoords="axes fraction", textcoords="axes fraction",
                            rotation=90, va="center", ha="center",
                            fontsize=12, fontweight="bold")
            fig.colorbar(im, ax=ax)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
