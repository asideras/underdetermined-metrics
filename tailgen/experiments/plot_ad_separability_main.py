"""The main-text separability figure: DINOv2, AUROC and AP, five scenarios.

2 rows (AUROC, average precision) x 5 columns (scenario). One backbone, because
the claim this figure supports is about SCENARIOS, not about extractors: where
the anomalies are separable at all, and where no admissible detector can find
them however hard it tries.

WHY THIS FIGURE IS IN THE PAPER. It is the control for the aggregation result.
The 2x2 shows a tail statistic recovering contamination on faces and not on
bald; on its own that could mean the tail aggregator is simply weak on the
attribute scenarios. This rules that out: with the SAME features, a battery of
nine detectors -- including one fitted WITH anomaly labels -- also fails on the
attribute scenarios. The information is not in the embedding, so no aggregator
could have found it, and the asymmetry in the 2x2 is a property of the data
rather than of the method.

READ THE SUPERVISED LINE FIRST. It is black and dashed, fitted with labels, and
it bounds what any unsupervised scorer here could achieve. Where it is high and
the coloured lines are at chance, the SCORERS are the bottleneck. Where it is
low too, the EMBEDDING is, and a better statistic cannot help.

BELOW CHANCE IS A RESULT, NOT NOISE. The y axis runs to 0, not to 0.5. A curve
under the chance line means the detector ranks a merely DEGRADED normal as more
anomalous than a real anomaly -- the underdetermination pathology seen per
sample, and the mechanism behind flat iso-contours.

Drawn from the finished CSV; fits nothing.

    python tailgen/experiments/plot_ad_separability_main.py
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

import ad_separability as AD
import plot_underdetermination as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKBONE = "dinov2"
ORDER = P.SCENARIO_ORDER
PANELS = [("auroc", "AUROC"), ("ap", "average precision")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=os.path.join(
        REPO, "output", "ad_separability", "ad_clip_inception_dinov2.csv"))
    ap.add_argument("--out", default=os.path.join(
        REPO, "output", "03_ad_separability", "ad_separability_main.png"))
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--scenarios", nargs="+", default=ORDER)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df.backbone == args.backbone]
    if df.empty:
        raise SystemExit(f"no rows for backbone {args.backbone} in {args.csv}")
    scenarios = [s for s in args.scenarios if s in set(df.scenario)]

    # The battery's own colours and order, imported rather than restated, so this
    # figure and the diagnostic one cannot disagree about which line is which.
    names = AD.scorer_order(df.scorer.unique())
    cmap = plt.get_cmap("tab10")
    colour = {n: cmap(i % 10) for i, n in enumerate(AD.UNSUPERVISED)}
    colour[AD.SUPERVISED] = "black"
    prev = float(df.ap_chance.iloc[0])
    chance = {"auroc": 0.5, "ap": prev}

    fig, axes = plt.subplots(len(PANELS), len(scenarios),
                             figsize=(2.35 * len(scenarios), 2.0 * len(PANELS)),
                             squeeze=False, sharex=True, sharey="row")
    for j, sc in enumerate(scenarios):
        for i, (metric, ylab) in enumerate(PANELS):
            ax = axes[i][j]
            for n in names:
                d = df[(df.scenario == sc) & (df.scorer == n)].sort_values("delta_pct")
                if d.empty:
                    continue
                sup = n == AD.SUPERVISED
                ax.plot(d.delta_pct, d[metric], lw=1.9 if sup else 1.1,
                        ls="--" if sup else "-", color=colour.get(n, "0.5"),
                        label=n, zorder=5 if sup else 2)
            ax.axhline(chance[metric], color="0.55", lw=0.8, ls=":", zorder=1)
            # Full range: values BELOW chance are the point, not an artefact.
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(df.delta_pct.min(), df.delta_pct.max())
            ax.tick_params(labelsize=7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(P.PRETTY_SC.get(sc, sc), fontsize=9.5,
                             fontweight="bold", pad=4)
            if i == len(PANELS) - 1:
                ax.set_xlabel(r"$\delta$", fontsize=12, labelpad=1)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9)
    # One legend for the whole figure, under it: nine entries will not fit inside
    # a panel at this size without covering the curves they label.
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, ncol=5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, -0.09), columnspacing=1.4, handlelength=1.6,
               handletextpad=0.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {args.out}")

    # The numbers a caption would quote, at the two ends of the degradation axis.
    ds = sorted(df.delta_pct.unique())
    for metric, _ in PANELS:
        for d in (ds[0], ds[-1]):
            t = (df[df.delta_pct == d].pivot_table(index="scorer", columns="scenario",
                                                   values=metric)
                 .reindex(index=names, columns=scenarios))
            print(f"\n{metric.upper()} at delta={d:g}%  "
                  f"(chance {chance[metric]:g})\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
