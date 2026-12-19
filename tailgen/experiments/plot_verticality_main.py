"""The main-text verticality figure: one compact row, all backbones at once.

Verticality condenses each contour panel of <scenario>_overview.png into a
single number, so the whole benchmark fits where two contour panels used to:

    verticality(Z) = <|dZ/dalpha|> / (<|dZ/dalpha|> + <|dZ/ddelta|>)

with the grid rescaled to the unit square and Z min-max normalised, so neither
the axes' units nor the metric's scale decides the answer (see
tailgen/experiments/verticality.py, which computes it). 1 = contours vertical, the score
reads contamination alone; 0.5 = diagonal, underdetermined -- one score, two
different failures; 0 = horizontal, fidelity alone.

    python tailgen/experiments/plot_verticality_main.py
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

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DROP = ["count-shapes"]
SHORT_BB = {"inception": "InceptionV3", "clip": "CLIP ViT-B/32", "dinov2": "DINOv2 ViT-L/14"}
SHORT_SC = P.PRETTY_SC
# Five bars in one group: a grey ramp is unreadable at this size, so identity is
# carried by hue. Categorical slots 1-5 of the reference palette, in fixed order
# (validated for adjacent pairs, which is what grouped bars put side by side).
# Six series now: FD, MMD, Precision, Density, Recall, Coverage.
PALETTE = ["#2a78d6", "#7b4fc9", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SHORT_M = {"fd": "FD", "mmd": "MMD", "precision": "Precision", "density": "Density",
           "recall": "Recall", "coverage": "Coverage"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp",
                    default=os.path.join(REPO, "output", "02_underdetermination", "elastic"))
    ap.add_argument("--out", default=os.path.join(REPO, "output", "02_underdetermination",
                                                  "elastic", "verticality_main.png"))
    ap.add_argument("--drop", nargs="+", default=DROP)
    ap.add_argument("--drop-metrics", nargs="+", default=[],
                    help="Metric names (no backbone prefix) to leave out entirely.")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    t = pd.read_csv(os.path.join(args.inp, "verticality.csv"))
    t = t[~t.scenario.isin(args.drop) & ~t.stat.isin(args.drop_metrics)]

    scenarios = sorted(t.scenario.unique())
    backbones = [b for b in P.BACKBONE_ORDER if b in set(t.backbone)]
    stats = [s for s in P.METRIC_ORDER if s in set(t.stat)]
    w = 0.8 / len(stats)

    fig, axes = plt.subplots(1, len(backbones), figsize=(3.3 * len(backbones), 2.5),
                             sharey=True, squeeze=False)
    x = np.arange(len(scenarios), dtype=float)
    for i, bb in enumerate(backbones):
        ax = axes[0][i]
        for j, s in enumerate(stats):
            v = [t.loc[(t.scenario == sc) & (t.backbone == bb) & (t.stat == s),
                       "verticality"].pipe(lambda z: z.iloc[0] if len(z) else np.nan)
                 for sc in scenarios]
            ax.bar(x + (j - (len(stats) - 1) / 2) * w, v, w * 0.9,
                   color=PALETTE[j % len(PALETTE)], edgecolor="black",
                   linewidth=0.4, zorder=2, label=SHORT_M.get(s, s))
        # 0.5 is not "bad" in itself: it is the level set where the surface moves
        # equally fast along both axes, so the two failures are exchangeable.
        ax.axhline(0.5, color="black", lw=0.9, ls="--", zorder=4)
        if i == 0:
            ax.text(-0.45, 0.52,
                    r"$|\partial M/\partial\alpha| = |\partial M/\partial\delta|$",
                    fontsize=7.5, va="bottom", ha="left")
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.5, len(scenarios) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_SC.get(s_, s_) for s_ in scenarios], fontsize=7.5, rotation=18, ha="right")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_title(SHORT_BB.get(bb, bb), fontsize=9, fontweight="bold", pad=3)
        ax.grid(axis="y", alpha=0.22, zorder=0, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_ylabel("verticality", fontsize=8.5)
    # One legend for all three panels, on top: the panels are then pure data.
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7.5, ncol=len(stats), frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.1, handlelength=1.2, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
