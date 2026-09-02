"""Stage 3: the contour figures, drawn by the real plotting code.

Thin wrapper around ``experiments/plot_underdetermination.py`` -- the figures a
method is judged on must be produced by exactly the same code that produces the
paper's, and any new metric column is picked up automatically.

On top it prints a VERTICALITY score, which is the quantity being iterated on.
With alpha on x and delta on y, a vertical iso-contour is a line of constant
alpha: the score does not move as degradation grows, so it reads contamination
alone. A diagonal contour is the failure the experiment exists to expose -- one
value, two different failure modes.

    verticality = mean|dZ/dalpha| / (mean|dZ/dalpha| + mean|dZ/ddelta|)

on the grid rescaled to the unit square with the metric's own range normalised
out, so the two axes' units and the metric's scale do not decide the answer.

    1.0  contours perfectly vertical -- pure contamination detector
    0.5  contours diagonal           -- underdetermined
    0.0  contours horizontal         -- pure fidelity detector

Run::

    python experiments/verticality.py
    python experiments/verticality.py --metrics clip_fd clip_mymetric
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plot_underdetermination as P

# Labels and orientation for metrics the paper's plotter does not know about.
# Patched onto it rather than edited into it: experiments/ stays untouched, and
# a new metric still lands in the same overview figure as the baselines.
EXTRA_PRETTY = {"null_energy": r"Null-space energy  $\mathrm{NSE}_q$"}
# Higher = a heavier tail of samples lying off the local reference flat. A
# squared length in feature space, so comparable across the cells of one grid
# but NOT across backbones.
EXTRA_LOWER_IS_BETTER = {"null_energy": True}


def register_extra_metrics(inp: str) -> list[str]:
    """Append any metric column the plotter has no slot for to the RIGHT end.

    ``P.METRIC_ORDER`` drives the overview grid's columns, so a suffix appended
    here becomes the rightmost panel of every backbone row -- the new method
    sitting next to the five baselines it has to beat, on the same axes.
    """
    known = set(P.METRIC_ORDER)
    extras: list[str] = []
    for path in sorted(glob.glob(os.path.join(inp, "grid_*.csv"))):
        for c in P.metric_cols(pd.read_csv(path, nrows=0)):
            bb, _, m = c.partition("_")
            if bb in P.BACKBONE_ORDER and m and m not in known and m not in extras:
                extras.append(m)
    if extras:
        P.METRIC_ORDER = P.METRIC_ORDER + extras
        for m in extras:
            P.PRETTY_M.setdefault(m, EXTRA_PRETTY.get(m, m.replace("_", " ").title()))
            P.LOWER_IS_BETTER.setdefault(m, EXTRA_LOWER_IS_BETTER.get(m, True))
    return extras


def verticality(df: pd.DataFrame, cols, alphas, deltas) -> pd.DataFrame:
    """Per metric: how much of its variation is explained by the alpha axis."""
    an = np.asarray(alphas, float)
    dn = np.asarray(deltas, float)
    an = (an - an.min()) / (float(np.ptp(an)) or 1.0)
    dn = (dn - dn.min()) / (float(np.ptp(dn)) or 1.0)
    rows = []
    for c in cols:
        Z = P.pivot(df, c, alphas, deltas)  # (delta, alpha)
        rng = float(np.nanmax(Z) - np.nanmin(Z))
        if not np.isfinite(rng) or rng <= 0:
            continue
        Zn = (Z - np.nanmin(Z)) / rng
        # np.gradient needs >=2 points per axis; the grid is checked upstream
        g_delta, g_alpha = np.gradient(Zn, dn, an)
        ga, gd = float(np.nanmean(np.abs(g_alpha))), float(np.nanmean(np.abs(g_delta)))
        rows.append({"metric": c, "d_dalpha": round(ga, 4), "d_ddelta": round(gd, 4),
                     "verticality": round(ga / (ga + gd), 4) if (ga + gd) else np.nan,
                     "range": round(rng, 6)})
    return pd.DataFrame(rows).sort_values("verticality", ascending=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="inp", default=os.path.join(REPO, "output", "underdetermination"))
    p.add_argument("--out", default=None, help="Default: alongside the CSVs.")
    p.add_argument("--metrics", nargs="+", default=None)
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--no-figures", action="store_true",
                   help="Only print the verticality table.")
    args = p.parse_args()
    out = args.out or args.inp

    extras = register_extra_metrics(args.inp)
    if extras:
        print(f"metrics not known to the paper plotter, appended rightmost: {extras}")

    if not args.no_figures:
        argv = ["plot_underdetermination.py", "--in", args.inp, "--out", out,
                "--dpi", str(args.dpi)]
        if args.metrics:
            argv += ["--metrics", *args.metrics]
        old, sys.argv = sys.argv, argv
        try:
            P.main()
        finally:
            sys.argv = old

    tables = []
    for path in sorted(glob.glob(os.path.join(args.inp, "grid_*.csv"))):
        sc = os.path.basename(path)[len("grid_"):-len(".csv")]
        df = pd.read_csv(path)
        alphas = sorted(df["alpha"].unique())
        deltas = sorted(df["delta_pct"].unique())
        if len(alphas) < 2 or len(deltas) < 2:
            print(f"[{sc}] grid is {len(alphas)}x{len(deltas)} -- no gradient, skipping")
            continue
        t = verticality(df, args.metrics or P.metric_cols(df), alphas, deltas)
        t.insert(0, "scenario", sc)
        tables.append(t)
        print(f"\n[{sc}] verticality  (1 = contours vertical / contamination only, "
              f"0.5 = diagonal / underdetermined, 0 = horizontal / fidelity only)")
        print(t.to_string(index=False))

    if tables:
        path = os.path.join(out, "verticality.csv")
        pd.concat(tables, ignore_index=True).to_csv(path, index=False)
        print(f"\nverticality -> {path}")


if __name__ == "__main__":
    main()
