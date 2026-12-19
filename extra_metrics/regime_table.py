"""The four contour regimes as one colour-coded markdown table, for OpenReview.

    python extra_metrics/regime_table.py
    python extra_metrics/regime_table.py --calibrate   # redraw the cutoff evidence

The figures cannot be uploaded in an OpenReview comment, so this renders the same
content as ``exchange_rate_extra_<family>.png`` as text: every new metric x every
degradation family in one table, each cell coloured by which of the four regimes
its normalised exchange rate falls in.

THE REPORTED NUMBER IS UNCHANGED. Every cell is ``signed_norm``, the same
normalised exchange rate the paper reports everywhere else -- Figure 8, the
per-family comparison, ``exchange_rate.csv``. Nothing is rescaled, re-estimated or
substituted, so a cell here and the corresponding bar in the paper are the same
quantity, and the comparative reading the paper relies on still holds: a metric at
-0.6 responds twice as much to hallucinations, relative to inlier quality, as one
at -0.3. The only thing added is four labels and four colours on top.

WHERE THE CUTOFFS COME FROM. rho-tilde is a slope, so it is unbounded and no
finite value is "vertical" in the limiting sense -- it diverges wherever
dM/ddelta passes through zero (measured range: [-3.04, +3.55] for these metrics,
[-10.97, +94.69] for the paper's six). Picking the cutoffs from the geometry of a
single contour segment is therefore the wrong move: it would say rho = -1 is
"45 degrees, merely diagonal", which is not what a panel at rho = -1 looks like.

They were read off the contours instead. ``--calibrate`` redraws
``_calibration_contours.png``: ten real (metric, scenario, backbone, family)
cells spanning the range, each drawn in the ORIGINAL (alpha, delta) axes, with
its rho-tilde in the title. Reading that figure:

    rho ~ -0.02, -0.08, -0.15   contours flat; the bands run straight across
    rho ~ -0.29, -0.55, -0.77   clearly diagonal
    rho ~ -1.01                 contours run nearly top-to-bottom
    rho ~ -3.04                 unambiguously vertical

Hence the cutoffs at 0.2 and 1.0. The reason rho = -1 already reads as
near-vertical, rather than as the 45 degrees a single segment at slope 1 would
be, is that rho-tilde is the MEDIAN of the pointwise slopes over the grid: at
rho = -1 half the contour segments are steeper than 45 degrees, and those
dominate the impression the panel gives.

    rho > +0.2        contours RISE: adding hallucinations IMPROVES the score
    |rho| <= 0.2      HORIZONTAL: blind to hallucinations, tracks inlier
                      quality alone. Not split by sign -- an alpha-gradient this
                      small does not carry a meaningful direction.
    -1 < rho < -0.2   DIAGONAL: a genuine trade, both failures move the score
    rho <= -1         HALLUCINATION-DOMINATED: contours near-vertical, the
                      metric barely reads inlier quality

COLOUR. OpenReview comments are markdown and strip style attributes, so the
default output colours with Unicode blocks, which render anywhere. The
``_html`` file uses coloured spans for any destination that allows them.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tailgen", "experiments"))

import plot_exchange_rate as X
import plot_underdetermination as P

FAMILIES = ["elastic", "noise", "blur", "jpeg"]
NEW_STATS = [("topp", "TopP"), ("topr", "TopR"),
             ("ip_alpha", "IP_alpha"), ("ir_beta", "IR_beta")]
OLD_STATS = [("fd", "FD"), ("mmd", "MMD"), ("precision", "Precision"),
             ("density", "Density"), ("recall", "Recall"), ("coverage", "Coverage")]

# (key, block, html colour, label, meaning)
REGIMES = [
    ("rewards",  "\U0001F7E5", "#d7301f", "rewards hallucinations",
     "contours rise: adding hallucinations IMPROVES the score"),
    ("blind",    "\U0001F7E7", "#e8702a", "blind to hallucinations",
     "contours horizontal: the metric tracks inlier quality alone"),
    ("trade",    "\U0001F7E8", "#b8860b", "genuine trade-off",
     "contours diagonal: both failures move the score, one buys off the other"),
    ("dominated", "\U0001F7E9", "#1a9850", "hallucination-dominated",
     "contours near-vertical: the metric reacts almost only to hallucinations "
     "and barely reads inlier quality"),
]
BLOCK = {k: b for k, b, _, _, _ in REGIMES}
HTML = {k: c for k, _, c, _, _ in REGIMES}
LABEL = {k: l for k, _, _, l, _ in REGIMES}


def regime(rho: float, flat: float, steep: float) -> str | None:
    if rho is None or not np.isfinite(rho):
        return None
    if abs(rho) <= flat:
        return "blind"
    if rho > 0:
        return "rewards"
    return "dominated" if rho <= -steep else "trade"


def load(root: str, paper_dir: str):
    new = pd.read_csv(os.path.join(root, "exchange_rate_extra_all_families.csv"))
    old = []
    for f in FAMILIES:
        p = os.path.join(paper_dir, f, "exchange_rate.csv")
        if os.path.exists(p):
            old.append(pd.read_csv(p).assign(degradation=f))
    return new, (pd.concat(old, ignore_index=True) if old else pd.DataFrame())


def cell(df, fam, sc, bb, stat, flat, steep, html: bool) -> str:
    r = df[(df.degradation == fam) & (df.scenario == sc)
           & (df.backbone == bb) & (df.stat == stat)]
    if not len(r):
        return "&mdash;"
    v = float(r["signed_norm"].iloc[0])
    g = regime(v, flat, steep)
    if g is None:
        return "&mdash;"
    # A value that rounds to zero must not print as "-0.00", which reads as a
    # formatting fault rather than as a horizontal contour.
    txt = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
    return (f'<span style="color:{HTML[g]}">&#9679; {txt}</span>' if html
            else f"{BLOCK[g]} {txt}")


def table(df, stats, scenarios, bb, flat, steep, html: bool) -> str:
    head = ["metric", "scenario"] + FAMILIES
    L = ["| " + " | ".join(head) + " |",
         "|" + "|".join("---" for _ in head) + "|"]
    for key, pretty in stats:
        for i, sc in enumerate(scenarios):
            cells = [cell(df, f, sc, bb, key, flat, steep, html) for f in FAMILIES]
            L.append("| " + " | ".join(
                [f"**{pretty}**" if i == 0 else "", X.SHORT_SC.get(sc, sc)] + cells)
                + " |")
    return "\n".join(L)


def counts(new, old, flat, steep) -> str:
    rows = []
    for name, df, stats in (("new (TopP&R, alpha-PR)", new, NEW_STATS),
                            ("paper's six", old, OLD_STATS)):
        if not len(df):
            continue
        d = df[df.stat.isin({k for k, _ in stats})].copy()
        d["regime"] = d.signed_norm.map(lambda v: regime(v, flat, steep))
        d = d.dropna(subset=["regime"])
        n = len(d)
        row = {"metric set": name, "cells": n}
        for k, _, _, _, _ in REGIMES:
            c = int((d.regime == k).sum())
            row[LABEL[k]] = f"{c} ({100.0 * c / n:.0f}%)"
        rows.append(row)
    t = pd.DataFrame(rows)
    L = ["| " + " | ".join(t.columns) + " |",
         "|" + "|".join("---" for _ in t.columns) + "|"]
    for _, r in t.iterrows():
        L.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(L)


def render(new, old, scenarios, bb, flat, steep, html: bool) -> str:
    marks = {k: (f'<span style="color:{HTML[k]}">&#9679;</span>' if html else BLOCK[k])
             for k, _, _, _, _ in REGIMES}
    # \lvert/\rvert, never a literal "|": inside a markdown table a bare pipe is
    # a COLUMN SEPARATOR even within $...$, so "$|\tilde\rho| \le 0.2$" splits
    # the legend row into two extra cells and shifts every column after it.
    rng = {"rewards": f"$> +{flat:g}$",
           "blind": f"$\\lvert\\tilde\\rho\\rvert \\le {flat:g}$",
           "trade": f"$-{steep:g} < \\tilde\\rho < -{flat:g}$",
           "dominated": f"$\\tilde\\rho \\le -{steep:g}$"}
    L = ["### Exchange rate $\\tilde\\rho$ for the two metrics the reviewer asked "
         "about, all four degradation families\n",
         f"One cell per (metric, scenario, degradation family), "
         f"{X.SHORT_BB.get(bb, bb)} features. $\\tilde\\rho$ is the same "
         "normalised exchange rate reported throughout the paper: the slope of "
         "the metric's level set in the $(\\alpha, \\delta)$ grid, negative when "
         "the two failures trade against each other. The colour marks which of "
         "four regimes the contours are in.\n",
         "| | regime | $\\tilde\\rho$ | what the metric is doing |",
         "|---|---|---|---|"]
    for k, _, _, lab, meaning in REGIMES:
        L.append(f"| {marks[k]} | **{lab}** | {rng[k]} | {meaning} |")
    L.append("")
    L.append(table(new, NEW_STATS, scenarios, bb, flat, steep, html))
    L.append("")
    L.append("The same table for the paper's six metrics, for comparison:\n")
    L.append(table(old, OLD_STATS, scenarios, bb, flat, steep, html))
    L.append("")
    L.append("All four regimes occur in both sets, in similar proportions. "
             "Counting every cell of the sweep -- all three extractors, all five "
             "scenarios, all four degradation families:\n")
    L.append(counts(new, old, flat, steep))
    L.append("")
    return "\n".join(L)


def calibrate(root: str, out: str) -> None:
    """Redraw the evidence the cutoffs were read off.

    Ten real cells spanning the rho-tilde range, each drawn in the ORIGINAL
    (alpha, delta) axes with square panels, so "how vertical is this" is a
    question about the picture rather than about a formula.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = pd.read_csv(os.path.join(root, "exchange_rate_extra_all_families.csv"))
    t = t.dropna(subset=["signed_norm"])
    targets = [-0.02, -0.08, -0.15, -0.30, -0.55, -0.80, -1.00, -1.30, -2.00, -3.00]
    rows, used = [], set()
    for tg in targets:
        for _, r in t.assign(d=(t.signed_norm - tg).abs()).sort_values("d").iterrows():
            k = (r.degradation, r.scenario, r.backbone, r.stat)
            if k in used:
                continue
            used.add(k)
            rows.append(r)
            break

    fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    for ax, r in zip(axes.ravel(), rows):
        df = pd.read_csv(os.path.join(root, r.degradation, f"grid_{r.scenario}.csv"))
        al = np.array(sorted(df.alpha.unique()), float)
        de = np.array(sorted(df.delta_pct.unique()), float)
        Z = P.pivot(df, f"{r.backbone}_{r.stat}", al, de)
        ax.pcolormesh(al, de, Z, shading="gouraud", cmap="viridis")
        cs = ax.contour(al, de, Z, levels=9, colors="white", linewidths=1.4)
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.3g")
        ax.set_xlim(al.min(), al.max())
        ax.set_ylim(de.min(), de.max())
        ax.set_title(f"rho={r.signed_norm:+.2f}   {r.stat} / {r.scenario} / "
                     f"{r.backbone} / {r.degradation}", fontsize=9, fontweight="bold")
        ax.set_xlabel("alpha")
        ax.set_ylabel("delta")
    fig.suptitle("What a given normalised exchange rate LOOKS like "
                 "(original axes, square panels)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.join(REPO, "output", "extra_metrics"))
    ap.add_argument("--paper-dir",
                    default=os.path.join(REPO, "output", "02_underdetermination"))
    ap.add_argument("--backbone", default="dinov2")
    ap.add_argument("--flat", type=float, default=0.2,
                    help="|rho-tilde| at or below this is a horizontal contour. "
                         "Read off the calibration figure; see the module docstring.")
    ap.add_argument("--steep", type=float, default=1.0,
                    help="rho-tilde at or below -this is a near-vertical contour.")
    ap.add_argument("--calibrate", action="store_true",
                    help="Also redraw _calibration_contours.png, the evidence "
                         "behind --flat and --steep.")
    args = ap.parse_args()

    if args.calibrate:
        calibrate(args.root, os.path.join(args.root, "_calibration_contours.png"))

    new, old = load(args.root, args.paper_dir)
    scenarios = [s for s in P.SCENARIO_ORDER if s in set(new.scenario)]
    for html, name in ((False, "regime_table.md"), (True, "regime_table_html.md")):
        md = render(new, old, scenarios, args.backbone, args.flat, args.steep, html)
        p = os.path.join(args.root, name)
        open(p, "w").write(md)
        print(f"-> {p}")
        if not html:
            print()
            print(md)


if __name__ == "__main__":
    main()
