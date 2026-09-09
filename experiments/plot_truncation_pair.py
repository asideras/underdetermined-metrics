"""The paired figure: one panel per metric, never one axis for all of them.

WHY SMALL MULTIPLES AND NOT ONE PLOT

The first version of this figure put every metric on one pair of axes,
normalised to its baseline. It is unreadable, and unreadably for a reason worth
stating rather than working around: the two regimes move the metrics by
DIFFERENT ORDERS OF MAGNITUDE. Across the psi axis FID moves by 90% of its
value and density by 96%; across the alpha axis every metric except recall moves
by under 1%. Any shared axis is then scaled by the global panel and the rare
panel is a row of flat lines at 1.0 -- which is, ironically, the result, but
drawn so that the reader cannot see which line is flat and which is not.

So: one small panel per metric, each with its OWN y axis in its OWN units.

  * Reading DOWN a column compares one metric between the two regimes, which is
    the comparison the experiment is about.
  * Reading ACROSS a row shows which metrics respond in that regime.
  * Nothing is normalised, so no normalisation choice can be doing the arguing.
    The per-panel annotation carries the magnitude instead: each bottom panel
    states the relative change from alpha = 0 to the largest alpha, which is the
    number the eye cannot read off a small axis.

THE TAU COLUMNS. CVaR at tau = 0.10 is the headline of the (alpha, delta) grid,
where alpha topped out at 0.10. Here alpha goes down to 0.002 and the tail
window has to follow it: at tau = 0.10 a 19-sample defect is 2% of the window.
tau = 0.002 cannot be a CSV column -- the 2-decimal naming convention shared with
aggregation_2x2.py collides below 0.01 -- so it is recomputed here from the saved
per-sample scores, which is what those arrays are for.

Run::

    python experiments/plot_truncation_pair.py
    python experiments/plot_truncation_pair.py --taus 0.001 0.01 0.10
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

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: (column key, display name, colour). Order is the reading order of the figure:
#: the set-level baselines first, then the two PRDC sides, then the aggregation
#: pair that the paper's decomposition puts side by side.
BASE_METRICS = [
    ("fid",       "FID",        "#111111"),
    ("precision", "precision",  "#1b7837"),
    ("density",   "density",    "#4393c3"),
    ("recall",    "recall",     "#762a83"),
    ("coverage",  "coverage",   "#e08214"),
    ("knn_mean",  r"$A_{knn}$ mean" "\n" r"(= CVaR$_{1.0}$)", "#7f7f7f"),
]
TAIL_COLOUR = "#d62728"


def cvar(s: np.ndarray, tau: float) -> float:
    """Mean of the largest round(tau*N) entries. Identical to aggregation_2x2's."""
    n = len(s)
    m = max(1, int(round(tau * n)))
    if m >= n:
        return float(s.mean())
    return float(np.partition(s, n - m)[n - m:].mean())


def load(args):
    """The two finished runs, plus the per-sample scores that let tau be free."""
    g = pd.read_csv(os.path.join(args.sweep_in, "truncation.csv"),
                    float_precision="round_trip").sort_values("psi")
    d = pd.read_csv(os.path.join(args.mix_in, "mixture.csv"),
                    float_precision="round_trip").sort_values("alpha")
    z = np.load(os.path.join(args.sweep_in, "scores.npz"))
    s_ref = z["s_ref"]
    s_psi = {float(p): z[f"s_{p:g}"] for p in z["psi"]}
    s_alpha = {}
    for a in d["alpha"]:
        f = os.path.join(args.mix_in, f"scores_alpha{a:g}.npy")
        if os.path.exists(f):
            s_alpha[float(a)] = np.load(f)
    return g, d, s_ref, s_psi, s_alpha


def calibrated(scores: dict, s_ref: np.ndarray, tau: float) -> dict:
    """CVaR_tau divided by the reference set's own CVaR_tau, at any tau.

    The same calibration the CSV columns carry -- 1.0 means "as heavy-tailed as
    the real data" -- but computed here so tau is not restricted to the values
    that survived the 2-decimal column convention.
    """
    den = cvar(s_ref, tau)
    return {k: cvar(v, tau) / den for k, v in scores.items()}


def draw(args) -> str:
    g, d, s_ref, s_psi, s_alpha = load(args)
    rare = d[d["alpha"] < 1.0].sort_values("alpha")
    taus = sorted(set(float(t) for t in args.taus), reverse=True)

    # every panel's series, as (values over psi, values over alpha)
    cols = []
    for key, name, colour in BASE_METRICS:
        if key not in g.columns or key not in rare.columns:
            continue
        cols.append((name, colour,
                     g["psi"].to_numpy(), g[key].to_numpy(),
                     rare["alpha"].to_numpy(), rare[key].to_numpy()))
    for t in taus:
        cp = calibrated(s_psi, s_ref, t)
        ca = calibrated(s_alpha, s_ref, t)
        px = np.array([p for p in g["psi"] if float(p) in cp])
        ax_ = np.array([a for a in rare["alpha"] if float(a) in ca])
        cols.append((rf"$A_{{knn}}$ CVaR$_{{{t:g}}}$", TAIL_COLOUR,
                     px, np.array([cp[float(p)] for p in px]),
                     ax_, np.array([ca[float(a)] for a in ax_])))

    if not getattr(args, "no_match_alpha", False):
        # CVaR AT THE TRUE DEFECT RATE. Each alpha cell is aggregated over a window
        # of exactly its own contaminated fraction, so the statistic is asked to
        # average the samples the defect actually put there and nothing else.
        #
        # THIS IS AN ORACLE AND MUST BE LABELLED ONE. tau = alpha uses the
        # ground-truth contamination rate, which nobody has at test time -- it is
        # the CEILING of what this aggregator could do if the rate were known, not
        # an operating point. The fixed-tau column beside it is the honest one.
        #
        # Both the numerator and the denominator move with tau, since the
        # reference tail is recalibrated at each window; that is what keeps 1.0
        # meaning "as heavy-tailed as the real data" at every point of the curve.
        a_lo = float(min(a for a in rare["alpha"] if a > 0))
        ax_, av = [], []
        for a in rare["alpha"]:
            a = float(a)
            if a not in s_alpha:
                continue
            # alpha = 0 has no defect and no matched window; it is drawn at the
            # smallest window the curve uses, so the baseline is the same
            # statistic as its first data point rather than an undefined one.
            t = a if a > 0 else a_lo
            ax_.append(a)
            av.append(cvar(s_alpha[a], t) / cvar(s_ref, t))
        cols.append((r"$A_{knn}$ CVaR$_{\tau=\alpha}$" "\n" r"(oracle $\tau$)",
                     TAIL_COLOUR, None, None, np.array(ax_), np.array(av)))

    n = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(1.85 * n, 5.1), squeeze=False)
    psi_clean = float(rare.attrs.get("psi_clean", d["psi_clean"].iloc[0]))
    psi_bad = float(d["psi_bad"].iloc[0])
    a_max = float(rare["alpha"].max())
    lin = float(min(a for a in rare["alpha"] if a > 0))

    for c, (name, colour, px, pv, ax_, av) in enumerate(cols):
        top, bot = axes[0][c], axes[1][c]
        top.set_title(name, fontsize=9)
        if px is None:
            # No global counterpart, and saying so is better than inventing one.
            # In the global regime EVERY sample carries the defect, so the true
            # rate is alpha = 1 and the matched window is the whole set -- the
            # matched statistic reduces exactly to the mean panel. That identity
            # is the reason a mean suffices when the defect is not rare, so it is
            # written here rather than drawn as a duplicate curve.
            top.axis("off")
            top.text(0.5, 0.5,
                     r"$\alpha=1$ here: every sample carries the defect,"
                     "\n"
                     r"so $\tau=\alpha=1$ and this IS the mean panel",
                     ha="center", va="center", fontsize=7.5, color="0.35",
                     wrap=True, transform=top.transAxes)
        else:
            top.plot(px, pv, "o-", color=colour, lw=1.7, ms=3.5)
            top.axvline(psi_clean, color="0.75", lw=0.9, ls="--")
            top.tick_params(labelsize=7)

        bot.plot(ax_, av, "o-", color=colour, lw=1.7, ms=3.5)
        bot.set_xscale("symlog", linthresh=lin)
        bot.tick_params(labelsize=7)
        # The magnitude, in words, because a small axis cannot show it. Relative
        # to the alpha = 0 cell -- which IS the psi_clean sample set, so the two
        # rows of a column share their baseline.
        v0, v1 = float(av[0]), float(av[-1])
        pct = 100 * (v1 - v0) / (abs(v0) if v0 else 1.0)
        # In the TITLE, not inside the axes: at these scales every panel's curve
        # runs through the middle of its own box and an annotation placed there
        # lands on top of the data.
        bot.set_title(f"{pct:+.1f}%", fontsize=9.5, color=colour, weight="bold", pad=3)
        if c == 0:
            top.set_ylabel(rf"GLOBAL" "\n" rf"x = $\psi$, all samples", fontsize=8.5)
            bot.set_ylabel(rf"RARE" "\n" rf"x = $\alpha$ at $\psi$={psi_bad:g}",
                           fontsize=8.5)
        bot.margins(x=0.08)
        if px is not None:
            top.margins(x=0.08)

    for c in range(n):
        if cols[c][2] is not None:
            axes[0][c].set_xlabel(r"$\psi$", fontsize=8)
        axes[1][c].set_xlabel(r"$\alpha$", fontsize=8)

    fig.suptitle(
        rf"one checkpoint, one reference set, one feature space, one scorer -- only the "
        rf"RATE of the defect differs."
        "\n"
        rf"top: $\psi$ applied to every sample (dashed: $\psi$={psi_clean:g}, the "
        rf"baseline).   bottom: a fraction $\alpha$ drawn at $\psi$={psi_bad:g}, the rest "
        rf"at $\psi$={psi_clean:g}.   % = change from $\alpha$=0 to $\alpha$={a_max:g}",
        fontsize=9, y=1.045)
    fig.tight_layout()
    out = os.path.join(args.out, "truncation_global_vs_rare.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep-in", default=os.path.join(REPO, "output", "truncation"))
    p.add_argument("--mix-in", default=os.path.join(REPO, "output", "truncation_mixture"))
    p.add_argument("--taus", type=float, nargs="+", default=[0.10],
                   help="One panel per FIXED tau, recomputed from the saved per-sample "
                        "scores so tau is not limited to the CSV's 2dp columns. The "
                        "matched-tau column (tau = alpha) is added separately unless "
                        "--no-match-alpha.")
    p.add_argument("--no-match-alpha", action="store_true",
                   help="Drop the CVaR(tau = alpha) column.")
    p.add_argument("--out", default=os.path.join(REPO, "figures"))
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print(f"[plot] -> {draw(args)}")


if __name__ == "__main__":
    main()
