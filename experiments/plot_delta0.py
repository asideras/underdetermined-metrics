"""The delta = 0 slice: how each metric responds to contamination ALONE.

The 2-D grid answers "can this metric tell the two failures apart". This answers
the prior question -- with no fidelity loss at all, does the metric even move
with alpha, and how? A metric that is flat here cannot read contamination under
any degradation, and a metric whose response is strongly curved cannot be
inverted into an estimate of alpha even when it does move.

WHAT LINEAR MEANS PER METRIC, before looking at the plot. At delta = 0 the
generated cloud is exactly Pg = (1 - alpha) Pr' + alpha Pa, so:

  precision, density   sample averages over Pg -> LINEAR in alpha
  null_energy          tail mean; the top q|Pg| is the alpha|Pg| anomalies plus
                       the (q - alpha)|Pg| worst inliers, and that second slice
                       gets more extreme as alpha grows -> affine only
                       approximately, and only while alpha < q
  fd                   ||mu_g - mu_r||^2 = alpha^2 ||mu_a - mu_r||^2
                       -> QUADRATIC, convex, by construction
  coverage, recall     "does ANY fake land here" -> saturating, concave

So the diagonal in the normalised panels is a prediction for two of the six, an
approximation for the candidate, and a thing FD is expected to fail. Reading a
curve as "wrong" without that in hand is a mistake.

Two figures, both drawn from the FINISHED grids -- no re-run, the delta = 0 row
is already in every grid_<scenario>.csv:

    delta0_normalised.png    every metric rescaled to [0, 1] over the alpha axis,
                             against the y = x diagonal. Above the diagonal =
                             saturating, below = accelerating.
    <scenario>_delta0.png    the same slice in each metric's own units, with the
                             straight chord drawn in for reference.

    delta0_linearity.csv     per (scenario, backbone, metric): the span, R^2 of a
                             linear fit, and the signed deviation at mid-alpha.

Run::

    python experiments/plot_delta0.py --in ./output/method --methods null_energy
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
HILITE = "#c2432d"
# A metric whose delta=0 span is under this fraction of its full-grid range is
# not responding to alpha at all; normalising it would divide noise by noise and
# draw a wild curve from nothing. Those are named in the panel instead.
FLAT_FRAC = 0.03


def slice_delta0(df: pd.DataFrame, col: str):
    """(alphas, values) along delta = 0, plus the metric's full-grid range."""
    z = df[df.delta_pct == df.delta_pct.min()].sort_values("alpha")
    full = df[col].to_numpy(float)
    return (z["alpha"].to_numpy(float), z[col].to_numpy(float),
            float(np.nanmax(full) - np.nanmin(full)))


def linearity(a: np.ndarray, v: np.ndarray) -> tuple:
    """R^2 of a straight-line fit, and the signed deviation at mid-alpha.

    The deviation is measured on the curve rescaled so its endpoints are (0,0)
    and (1,1): +ve means it sits ABOVE the chord (saturating/concave), -ve BELOW
    (accelerating/convex, which is what a quadratic in alpha looks like).
    """
    if len(a) < 3 or not np.isfinite(v).all():
        return float("nan"), float("nan")
    b, c = np.polyfit(a, v, 1)
    ss_res = float(((v - (b * a + c)) ** 2).sum())
    ss_tot = float(((v - v.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    den = v[-1] - v[0]
    if den == 0:
        return r2, float("nan")
    vn = (v - v[0]) / den
    an = (a - a[0]) / (a[-1] - a[0])
    return r2, float(np.interp(0.5, an, vn) - 0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=os.path.join(REPO, "output", "method"))
    ap.add_argument("--out", default=None, help="Default: alongside the CSVs.")
    ap.add_argument("--methods", nargs="+", default=["null_energy"],
                    help="Metric names to highlight as the candidate.")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()
    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)

    V.register_extra_metrics(args.inp)
    grids = sorted(glob.glob(os.path.join(args.inp, "grid_*.csv")))
    if not grids:
        raise SystemExit(f"no grid_*.csv under {args.inp}")
    dfs = {os.path.basename(p)[5:-4]: pd.read_csv(p, float_precision="round_trip")
           for p in grids}

    scenarios = sorted(dfs)
    backbones = [b for b in P.BACKBONE_ORDER
                 if any(c.partition("_")[0] == b for d in dfs.values()
                        for c in P.metric_cols(d))]
    stats = [m for m in P.METRIC_ORDER if m not in args.methods] + list(args.methods)
    # tab10's index 3 is a red almost identical to HILITE, so a baseline drawn
    # with it reads as a second candidate curve. The baselines are pinned to
    # hues that avoid it and the candidate keeps the red.
    cmap = plt.get_cmap("tab10")
    SAFE = [0, 1, 2, 4, 5, 6, 8, 9]      # every tab10 index except red (3) and grey (7)
    colour, n = {}, 0
    for m in stats:
        if m in args.methods:
            colour[m] = HILITE
        else:
            colour[m] = cmap(SAFE[n % len(SAFE)]); n += 1

    rows = []
    for sc, df in dfs.items():
        for bb in backbones:
            for m in stats:
                c = f"{bb}_{m}"
                if c not in df.columns:
                    continue
                a, v, rng = slice_delta0(df, c)
                span = abs(v[-1] - v[0])
                r2, dev = linearity(a, v)
                rows.append(dict(scenario=sc, backbone=bb, metric=m,
                                 v_at_0=v[0], v_at_max=v[-1], span=span,
                                 frac_of_full_range=span / rng if rng else np.nan,
                                 r2_linear=r2, mid_deviation=dev,
                                 flat=bool(rng) and span / rng < FLAT_FRAC))
    lin = pd.DataFrame(rows)
    lin.to_csv(os.path.join(out, "delta0_linearity.csv"), index=False)

    # ---- figure 1: everything normalised, against the diagonal ------------
    fig, axes = plt.subplots(len(backbones), len(scenarios),
                             figsize=(3.6 * len(scenarios), 3.3 * len(backbones)),
                             squeeze=False, sharex=True, sharey=True)
    for i, bb in enumerate(backbones):
        for j, sc in enumerate(scenarios):
            ax, df = axes[i][j], dfs[sc]
            flat = []
            for m in stats:
                c = f"{bb}_{m}"
                if c not in df.columns:
                    continue
                a, v, rng = slice_delta0(df, c)
                if rng and abs(v[-1] - v[0]) / rng < FLAT_FRAC:
                    flat.append(P.PRETTY_M.get(m, m))
                    continue
                cand = m in args.methods
                an = (a - a[0]) / (a[-1] - a[0])
                vn = (v - v[0]) / (v[-1] - v[0])
                ax.plot(an, vn, marker="o", ms=3.2 if cand else 2.4,
                        lw=2.8 if cand else 1.4, color=colour[m],
                        label=P.PRETTY_M.get(m, m) + (" (yours)" if cand else ""),
                        zorder=5 if cand else 2)
            ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="black", zorder=1)
            ax.set_xlim(0, 1); ax.set_ylim(-0.08, 1.08)
            ax.grid(alpha=0.22)
            if flat:
                ax.text(0.03, 0.97, "flat in $\\alpha$:\n" + "\n".join(flat),
                        transform=ax.transAxes, va="top", fontsize=6.2, color="0.35")
            if i == 0:
                ax.set_title(sc, fontsize=10, fontweight="bold")
            if i == len(backbones) - 1:
                ax.set_xlabel(r"contamination $\alpha$  (rescaled)")
            if j == 0:
                ax.set_ylabel(f"{P.PRETTY_BB.get(bb, bb)}\nmetric (rescaled)", fontsize=8.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colour[m], lw=2.8 if m in args.methods else 1.4,
                      marker="o", ms=3.2 if m in args.methods else 2.4,
                      label=P.PRETTY_M.get(m, m) + (" (yours)" if m in args.methods else ""))
               for m in stats]
    handles.append(Line2D([], [], color="black", ls="--", lw=1.0, label="linear"))
    fig.legend(handles=handles, fontsize=8.5, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, -0.012), framealpha=0.95)
    fig.suptitle(
        r"$\delta = 0$: response to contamination alone, each metric rescaled to its own "
        r"endpoints." "\n"
        "Dashed = linear. Above it the metric saturates; below it, it accelerates "
        r"(FD is $\propto\alpha^2$ and belongs there).", fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    p1 = os.path.join(out, "delta0_normalised.png")
    fig.savefig(p1, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2, per scenario: the same slice in real units -------------
    made = []
    for sc, df in dfs.items():
        cols = [m for m in stats if any(f"{b}_{m}" in df.columns for b in backbones)]
        fig, axes = plt.subplots(len(backbones), len(cols),
                                 figsize=(2.9 * len(cols), 2.7 * len(backbones)),
                                 squeeze=False)
        for i, bb in enumerate(backbones):
            for j, m in enumerate(cols):
                ax = axes[i][j]
                c = f"{bb}_{m}"
                if c not in df.columns:
                    ax.axis("off"); continue
                a, v, _ = slice_delta0(df, c)
                cand = m in args.methods
                ax.plot(a, v, marker="o", ms=3, lw=2.2 if cand else 1.5,
                        color=colour[m], zorder=3)
                # the straight chord between the endpoints: deviation from it IS
                # the nonlinearity, shown in the metric's own units
                ax.plot([a[0], a[-1]], [v[0], v[-1]], ls="--", lw=1.0,
                        color="0.35", zorder=2)
                ax.grid(alpha=0.22)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
                if i == 0:
                    ax.set_title(P.PRETTY_M.get(m, m) + (" (yours)" if cand else ""),
                                 fontsize=9, fontweight="bold")
                if i == len(backbones) - 1:
                    ax.set_xlabel(r"$\alpha$", fontsize=9)
                if j == 0:
                    ax.set_ylabel(P.PRETTY_BB.get(bb, bb), fontsize=8.5, fontweight="bold")
        fig.suptitle(f"{sc} at $\\delta = 0$: metric value against contamination, "
                     "own units. Dashed = the straight line through the endpoints.",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        p = os.path.join(out, f"{sc}_delta0.png")
        fig.savefig(p, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        made.append(p)

    print(f"-> {p1}")
    for p in made:
        print(f"-> {p}")
    print(f"-> {os.path.join(out, 'delta0_linearity.csv')}")
    show = lin[~lin.flat].copy()
    print("\nlinearity of the delta=0 response  (R^2 of a straight-line fit; "
          "mid_deviation +ve = saturating, -ve = accelerating)\n")
    print(show.groupby("metric")[["r2_linear", "mid_deviation"]]
              .agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
