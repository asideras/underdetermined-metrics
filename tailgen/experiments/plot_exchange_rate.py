"""The iso-contour exchange rate -- the paper's quantity, measured on the grid.

Verticality is a bounded summary; the theory is stated as a slope. Along a level
set of a metric M (the app:analytical_slope equation),

    d delta / d alpha |_M  =  -(dM/dalpha) / (dM/ddelta)

which reads directly: hold the score fixed, add contamination, and this is how
much degradation you must REMOVE to pay for it. Both quantities are in their own
units, so the ratio is a physical exchange rate -- points of degradation
(% of image width) per percentage point of contamination -- and needs no
normalisation, unlike verticality.

Estimated per grid cell by finite differences on the raw metric surface and
summarised by the median over cells (the ratio is heavy-tailed wherever
dM/ddelta passes through zero, so the mean is not usable). The figure plots the
SIGNED median in the rate's own units, percent of image width per point of
contamination. An earlier version rescaled both axes to [0, 1] over the sweep;
that is dropped, because every scenario here shares the same alpha and delta
grids, so the rescaling was one global constant (0.02) that relabelled the ticks
and moved no bar. The raw rate is physical and self-describing, which is what the
opening paragraph claims for it.

Plotted on a LINEAR axis, because the paper's claim is that these contours are
near-horizontal -- i.e. that the rate is ~0 -- and only a linear axis draws zero
as zero. The earlier symlog put its linear piece below every nonzero bar, which
inverted the intent: it stretched the near-zero region and drew a rate of 0.046
(contours rising by 4.6% of the panel) at 56% of the axis height. Sign reads as
before: negative means the contours fall (both failures move the score the same
way, so they genuinely trade), positive means they rise (one failure improves the
score), and a metric whose sign is mixed across the grid has a median near zero,
which is the honest summary of "no consistent trade".

The rate is unbounded. The axis is therefore a zoom, not a range: +/-0.25 clips 7
of the 90 bars and buys height for the 83 that matter, which is the point, since
the claim being made is that most of these contours are near-horizontal. Nothing
sits between 0.25 and the outliers, so a wider axis is empty space. Clipped bars
are marked with a caret and their values are in ``exchange_rate.csv``.

    python tailgen/experiments/plot_exchange_rate.py
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_underdetermination as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DROP = []            # every scenario, shapes included
SHORT_BB = {"inception": "InceptionV3", "clip": "CLIP ViT-B/32", "dinov2": "DINOv2 ViT-L/14"}
SHORT_SC = P.PRETTY_SC
SHORT_M = {"fd": "FD", "mmd": "MMD", "precision": "Precision", "density": "Density",
           "recall": "Recall", "coverage": "Coverage"}
CLIP = 0.25          # beyond this, drawn as a caret; see the note in the docstring
# Six series now: FD, MMD, Precision, Density, Recall, Coverage.
PALETTE = ["#2a78d6", "#7b4fc9", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def exchange_rates(inp: str, scenarios, backbones, stats) -> pd.DataFrame:
    """Median d delta / d alpha along the level sets, in %-width per point of alpha.

    ``rate`` is the median magnitude (used by plot_aggregation_2x2), ``signed_rate``
    the median of the signed slope, ``signed_norm`` that slope with alpha and delta
    each rescaled to [0, 1] over the sweep (plotted here)."""
    rows = []
    for sc in scenarios:
        df = pd.read_csv(os.path.join(inp, f"grid_{sc}.csv"))
        alphas = np.array(sorted(df["alpha"].unique()), float)
        deltas = np.array(sorted(df["delta_pct"].unique()), float)
        for bb in backbones:
            for s in stats:
                c = f"{bb}_{s}"
                if c not in df.columns:
                    continue
                Z = P.pivot(df, c, alphas, deltas)            # (delta, alpha)
                g_delta, g_alpha = np.gradient(Z, deltas, alphas)
                with np.errstate(divide="ignore", invalid="ignore"):
                    slope = -g_alpha / g_delta
                v = slope[np.isfinite(slope)]
                if not v.size:
                    continue
                # Sign is a property of the metric, not of the trade: when both
                # failures move the score the same way the slope is negative
                # (buy contamination, sell degradation). The magnitude is the rate.
                rows.append({"scenario": sc, "backbone": bb, "stat": s,
                             "rate_per_alpha": float(np.median(np.abs(v))),
                             "signed_per_alpha": float(np.median(v)),
                             "frac_trading": float(np.mean(v < 0)),
                             # delta/alpha ranges of the sweep: rescales both to [0, 1]
                             "sweep_scale": float(np.ptp(alphas) / np.ptp(deltas))})
    t = pd.DataFrame(rows)
    # One point of alpha = 0.01, so the plotted rate is per percentage point.
    t["rate"] = t.rate_per_alpha * 0.01
    t["signed_rate"] = t.signed_per_alpha * 0.01
    t["signed_norm"] = t.signed_per_alpha * t.sweep_scale
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=os.path.join(REPO, "output", "02_underdetermination"))
    ap.add_argument("--out", default=os.path.join(REPO, "output", "02_underdetermination", "exchange_rate_main.png"))
    ap.add_argument("--drop", nargs="+", default=DROP)
    ap.add_argument("--drop-metrics", nargs="+", default=[])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    ref = pd.read_csv(os.path.join(args.inp, "verticality.csv"))
    # Fixed order, not alphabetical: the bars have to line up with the other
    # main-text figures for the reader to carry a scenario across them.
    keep = set(ref.scenario) - set(args.drop)
    scenarios = ([s_ for s_ in P.SCENARIO_ORDER if s_ in keep]
                 + sorted(keep - set(P.SCENARIO_ORDER)))
    backbones = [b for b in P.BACKBONE_ORDER if b in set(ref.backbone)]
    stats = [s for s in P.METRIC_ORDER
             if s in set(ref.stat) and s not in args.drop_metrics]

    t = exchange_rates(args.inp, scenarios, backbones, stats)
    t.to_csv(os.path.join(args.inp, "exchange_rate.csv"), index=False)

    w = 0.8 / len(stats)
    fig, axes = plt.subplots(1, len(backbones), figsize=(3.3 * len(backbones), 2.5),
                             sharey=True, squeeze=False)
    x = np.arange(len(scenarios), dtype=float)
    for i, bb in enumerate(backbones):
        ax = axes[0][i]
        for j, s in enumerate(stats):
            v = np.array([t.loc[(t.scenario == sc) & (t.backbone == bb) & (t.stat == s),
                                "signed_rate"].pipe(lambda z: z.iloc[0] if len(z) else np.nan)
                          for sc in scenarios], float)
            xs = x + (j - (len(stats) - 1) / 2) * w
            ax.bar(xs, np.clip(v, -CLIP, CLIP), w * 0.9,
                   color=PALETTE[j % len(PALETTE)], edgecolor="black",
                   linewidth=0.4, zorder=2, label=SHORT_M.get(s, s))
            # Off-scale bars keep their sign and say so, rather than silently
            # reading as exactly +/-1.
            for xi, raw in zip(xs, v):
                if np.isfinite(raw) and abs(raw) > CLIP:
                    ax.plot(xi, np.sign(raw) * CLIP * 1.06,
                            marker="^" if raw > 0 else "v", ms=3.5,
                            color=PALETTE[j % len(PALETTE)], mec="black", mew=0.4,
                            zorder=5, clip_on=False)
        # Linear and zoomed, so that a bar near zero, which is a
        # near-horizontal contour, still reads as one.
        ax.set_ylim(-CLIP * 1.15, CLIP * 1.15)
        ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.axhline(0, color="black", lw=0.8, zorder=4)
        ax.set_xlim(-0.5, len(scenarios) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_SC.get(s_, s_) for s_ in scenarios],
                           fontsize=7.5, rotation=18, ha="right")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_title(SHORT_BB.get(bb, bb), fontsize=9, fontweight="bold", pad=3)
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_ylabel(r"$d\delta/d\alpha\,|_{M}$", fontsize=10)
            ax.text(0.02, 0.98, "contours rise", fontsize=6.8, va="top",
                    transform=ax.transAxes)
            ax.text(0.02, 0.02, "contours fall", fontsize=6.8, va="bottom",
                    transform=ax.transAxes)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7.5, ncol=len(stats), frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.1, handlelength=1.2, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"-> {args.out}")
    print(t.pivot_table(index=["scenario", "backbone"], columns="stat",
                        values="signed_rate").round(3).to_string())
    print(f"\nfraction of cells where the two failures genuinely trade: "
          f"{t.frac_trading.min():.2f}-{t.frac_trading.max():.2f}")


if __name__ == "__main__":
    main()
