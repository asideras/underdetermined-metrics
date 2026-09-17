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
SIGNED median, with both axes rescaled to the sweep ([0, 1] over the alpha and
delta ranges) so a rate of -1 trades the whole contamination range for the whole
degradation range. The rescaling multiplies every rate by the same constant, so
signs and relative heights are unchanged. Plotted on a symlog axis whose linear
piece (|rate| < 1e-3) lies below every nonzero bar, i.e. log everywhere it matters: negative means the contours fall (both failures
move the score the same way, so they genuinely trade), positive means they rise
(one failure improves the score). A metric whose sign is mixed across the grid
has a median near zero, which is the honest summary of "no consistent trade".

    python experiments/plot_exchange_rate.py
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
import plot_method as M

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DROP = []            # every scenario, shapes included
SHORT_BB = {"inception": "InceptionV3", "clip": "CLIP ViT-B/32", "dinov2": "DINOv2 ViT-L/14"}
SHORT_SC = P.PRETTY_SC
SHORT_M = {"fd": "FD", "precision": "Precision", "density": "Density",
           "recall": "Recall", "coverage": "Coverage"}
LINTHRESH = 1e-3     # below the smallest nonzero |rate|, so every bar is on the log part
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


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
    ap.add_argument("--in", dest="inp", default=os.path.join(REPO, "output", "underdetermination"))
    ap.add_argument("--out", default=os.path.join(REPO, "figures", "exchange_rate_main.png"))
    ap.add_argument("--drop", nargs="+", default=DROP)
    ap.add_argument("--drop-metrics", nargs="+", default=[])
    ap.add_argument("--methods", nargs="+", default=[],
                    help="Metrics to draw as the highlighted candidate. Empty: every "
                         "metric is a baseline, which is what the paper now shows.")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    ref = pd.read_csv(os.path.join(args.inp, "verticality_by_metric.csv"))
    # Fixed order, not alphabetical: the bars have to line up with the other
    # main-text figures for the reader to carry a scenario across them.
    keep = set(ref.scenario) - set(args.drop)
    scenarios = ([s_ for s_ in P.SCENARIO_ORDER if s_ in keep]
                 + sorted(keep - set(P.SCENARIO_ORDER)))
    backbones = [b for b in P.BACKBONE_ORDER if b in set(ref.backbone)]
    stats = [s for s in P.METRIC_ORDER if s in set(ref.stat)
             and s not in args.drop_metrics and s not in args.methods]
    stats += [m for m in args.methods if m in set(ref.stat) and m not in args.drop_metrics]

    t = exchange_rates(args.inp, scenarios, backbones, stats)
    t.to_csv(os.path.join(args.inp, "exchange_rate.csv"), index=False)

    w = 0.8 / len(stats)
    fig, axes = plt.subplots(1, len(backbones), figsize=(3.3 * len(backbones), 2.5),
                             sharey=True, squeeze=False)
    x = np.arange(len(scenarios), dtype=float)
    for i, bb in enumerate(backbones):
        ax = axes[0][i]
        n_base = 0
        for j, s in enumerate(stats):
            cand = s in args.methods
            v = [t.loc[(t.scenario == sc) & (t.backbone == bb) & (t.stat == s),
                       "signed_norm"].pipe(lambda z: z.iloc[0] if len(z) else np.nan)
                 for sc in scenarios]
            colour = M.HILITE if cand else PALETTE[n_base % len(PALETTE)]
            n_base += 0 if cand else 1
            ax.bar(x + (j - (len(stats) - 1) / 2) * w, v, w * 0.9, color=colour,
                   edgecolor="black", linewidth=0.6 if cand else 0.4,
                   zorder=3 if cand else 2, label=SHORT_M.get(s, s))
        # A log axis cannot cross zero; the symlog's linear piece is kept to a sliver
        # below every nonzero bar so the scale is logarithmic on both sides.
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.1)
        ticks = [-1, -0.1, -0.01, 0, 0.01, 0.1, 1]
        ax.set_yticks(ticks)
        ax.set_yticklabels([r"$0$" if t_ == 0 else
                            rf"${'-' if t_ < 0 else ''}10^{{{int(np.log10(abs(t_)))}}}$"
                            for t_ in ticks])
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
                        values="signed_norm").round(3).to_string())
    print(f"\nfraction of cells where the two failures genuinely trade: "
          f"{t.frac_trading.min():.2f}-{t.frac_trading.max():.2f}")


if __name__ == "__main__":
    main()
