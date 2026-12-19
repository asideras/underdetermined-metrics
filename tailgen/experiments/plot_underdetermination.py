"""Load the sweep CSVs and draw the iso-contour figures.

Deliberately separate from the sweep: the grid costs GPU-hours, the plots cost
seconds, and figure choices get revised far more often than the numbers do.

    python tailgen/experiments/plot_underdetermination.py --in ./output/underdetermination

Outputs, per scenario::

    <scenario>_overview.png     every metric in one figure
    <scenario>_<metric>.png     one metric, full size
    iso_pairs.csv               per (scenario, metric): the most widely separated
                                pair of cells that agree to within tolerance
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOWER_IS_BETTER = {"fd": True, "mmd": True, "precision": False, "recall": False,
                   "density": False, "coverage": False}

PRETTY_BB = {"inception": "Inception (InceptionV3)", "clip": "CLIP (ViT-B/32)",
             "dinov2": "DINOv2 (ViT-L/14)"}
PRETTY_M = {"fd": "FD", "mmd": "MMD", "precision": "Precision", "recall": "Recall",
            "density": "Density", "coverage": "Coverage"}

PRETTY_SC = {"attribute-bald": "bald", "attribute-glasses": "glasses",
             "ood-faces": "faces", "ood-scenes": "scenes",
             "count-shapes": "shapes"}

# Grouped by what the anomaly IS -- the two out-of-distribution scenarios, then
# the two attribute edits, then the counting one -- so the separable cases and
# the unreadable ones form adjacent blocks instead of being interleaved by
# alphabet. Every main-text figure orders its scenarios by this.
SCENARIO_ORDER = ["ood-faces", "ood-scenes", "attribute-bald",
                  "attribute-glasses", "count-shapes"]

# Rows are drawn only for backbones whose columns are actually in the grid.
BACKBONE_ORDER = ["inception", "clip", "dinov2"]
METRIC_ORDER = ["fd", "mmd", "precision", "density", "recall", "coverage"]


def pretty(col: str) -> str:
    bb, _, m = col.partition("_")
    if m == "fd":
        return PRETTY_BB.get(bb, f"FD ({bb})")
    return f"{PRETTY_M.get(m, m)} ({bb})"


def metric_cols(df: pd.DataFrame) -> list[str]:
    skip = {"scenario", "degradation", "alpha", "delta_pct", "s_in",
            "n_inliers", "n_anomalies", "n_total"}
    return [c for c in df.columns if c not in skip]


def pivot(df: pd.DataFrame, col: str, alphas, deltas) -> np.ndarray:
    p = df.pivot(index="delta_pct", columns="alpha", values=col)
    return p.reindex(index=deltas, columns=alphas).to_numpy(float)


def arrow_for(col: str) -> str:
    m = col.partition("_")[2]
    return "lower = better" if LOWER_IS_BETTER.get(m, True) else "higher = better"


DEFAULT_DELTA_LABEL = r"degradation  $\delta$  (% of image width)"


def delta_label(df) -> str:
    """The y-axis label for whichever degradation family wrote this grid.

    Read off the grid's own ``degradation`` column rather than passed in, so a
    JPEG grid cannot be drawn with the warp's units on the axis. Grids written
    before the column existed are elastic.
    """
    fam = "elastic"
    if "degradation" in getattr(df, "columns", ()):
        vals = df["degradation"].dropna().unique()
        if len(vals) > 1:
            raise SystemExit(f"grid mixes degradation families: {sorted(vals)}")
        if len(vals) == 1:
            fam = str(vals[0])
    sys.path.insert(0, REPO)
    from tailgen.degradation import get_family
    return rf"degradation  $\delta$  ({get_family(fam).unit_short})"


def draw(ax, Z, alphas, deltas, col, n_contours=8, title=None,
         show_xlabel=True, show_ylabel=True, cmap="viridis", contour_color="white",
         halo=True, ylabel=None):
    im = ax.pcolormesh(alphas, deltas, Z, shading="gouraud", cmap=cmap)
    if np.isfinite(Z).sum() > 3 and np.nanmax(Z) > np.nanmin(Z):
        # The iso-contours ARE the result: where one runs diagonally, the metric
        # is trading contamination against degradation at a constant score.
        cs = ax.contour(alphas, deltas, Z, levels=n_contours, colors=contour_color,
                        linewidths=1.1, alpha=0.85)
        lab = ax.clabel(cs, inline=True, fontsize=7, fmt="%.3g")
        if halo:
            # A dark outline around each line and label. Viridis runs from near
            # black to near yellow, so NO single line colour is legible over the
            # whole range -- white vanishes at the yellow end, anything dark at
            # the purple end. The halo decouples the two, which is what makes a
            # per-column contour colour safe rather than a legibility gamble.
            fx = [pe.Stroke(linewidth=2.2, foreground="0.15", alpha=0.55), pe.Normal()]
            for c in cs.collections:
                c.set_path_effects(fx)
            for t_ in lab:
                t_.set_path_effects([pe.Stroke(linewidth=1.8, foreground="0.15",
                                               alpha=0.7), pe.Normal()])
    ax.set_xlim(min(alphas), max(alphas))
    ax.set_ylim(min(deltas), max(deltas))
    if show_xlabel:
        ax.set_xlabel(r"contamination  $\alpha$")
    if show_ylabel:
        ax.set_ylabel(ylabel or DEFAULT_DELTA_LABEL)
    if title is None:
        title = f"{pretty(col)}\n({arrow_for(col)})"
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    return im


def iso_pairs(df: pd.DataFrame, cols, tol_frac: float = 0.02) -> pd.DataFrame:
    """Per metric, the two cells that agree most closely while lying furthest apart.

    "Agree" = |difference| <= tol_frac * the metric's full range over the grid.
    "Far apart" is measured on the grid normalised to the unit square, so the
    two axes' different units do not decide the winner. This is the numeric
    form of "the same score, two different failures".
    """
    a = df["alpha"].to_numpy(float)
    d = df["delta_pct"].to_numpy(float)
    an = (a - a.min()) / (float(np.ptp(a)) or 1.0)
    dn = (d - d.min()) / (float(np.ptp(d)) or 1.0)
    rows = []
    for c in cols:
        v = df[c].to_numpy(float)
        if not np.isfinite(v).any():
            continue
        rng = float(np.nanmax(v) - np.nanmin(v))
        if rng <= 0:
            continue
        tol = tol_frac * rng
        best = None
        for i, j in itertools.combinations(range(len(v)), 2):
            if not (np.isfinite(v[i]) and np.isfinite(v[j])) or abs(v[i] - v[j]) > tol:
                continue
            sep = float(np.hypot(an[i] - an[j], dn[i] - dn[j]))
            if best is None or sep > best[0]:
                best = (sep, i, j)
        if best is None:
            continue
        sep, i, j = best
        rows.append({"metric": c, "separation": round(sep, 4), "tol": round(tol, 6),
                     "alpha_A": a[i], "delta_A": d[i], "value_A": v[i],
                     "alpha_B": a[j], "delta_B": d[j], "value_B": v[j],
                     "abs_diff": round(abs(v[i] - v[j]), 6)})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="inp", default="./output/02_underdetermination/elastic")
    p.add_argument("--out", default=None, help="Default: alongside the CSVs.")
    p.add_argument("--metrics", nargs="+", default=None,
                   help="Subset of metric columns, e.g. dinov2_fd clip_fd.")
    p.add_argument("--dpi", type=int, default=130)
    args = p.parse_args()
    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)

    grids = sorted(glob.glob(os.path.join(args.inp, "grid_*.csv")))
    if not grids:
        raise SystemExit(f"no grid_*.csv under {args.inp}")

    all_iso = []
    for path in grids:
        sc = os.path.basename(path)[len("grid_"):-len(".csv")]
        df = pd.read_csv(path)
        cols = args.metrics or metric_cols(df)
        alphas = sorted(df["alpha"].unique())
        deltas = sorted(df["delta_pct"].unique())
        if len(alphas) < 2 or len(deltas) < 2:
            print(f"[{sc}] grid is {len(alphas)}x{len(deltas)} -- too small to contour, skipping")
            continue

        for c in cols:
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            im = draw(ax, pivot(df, c, alphas, deltas), alphas, deltas, c,
                      ylabel=delta_label(df))
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"{sc}_{c}.png"), dpi=args.dpi, bbox_inches="tight")
            plt.close(fig)

        cols_set = set(cols)
        backbones = [b for b in BACKBONE_ORDER
                     if any(c == f"{b}_{m}" for m in METRIC_ORDER for c in cols_set)]
        metrics_present = [m for m in METRIC_ORDER
                            if any(f"{b}_{m}" in cols_set for b in backbones)]
        nrow, ncol = len(backbones), len(metrics_present)
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 4.1 * nrow), squeeze=False)
        for i, bb in enumerate(backbones):
            for j, m in enumerate(metrics_present):
                ax = axes[i][j]
                c = f"{bb}_{m}"
                if c not in cols_set:
                    ax.axis("off")
                    continue
                # Table-style layout: column header (metric) only on the top row,
                # row label (extractor) only on the first column, to avoid
                # repeating both in every subplot's own title.
                title = f"{PRETTY_M.get(m, m)}\n({arrow_for(c)})" if i == 0 else ""
                im = draw(ax, pivot(df, c, alphas, deltas), alphas, deltas, c,
                          ylabel=delta_label(df),
                          n_contours=6, title=title,
                          show_xlabel=(i == nrow - 1), show_ylabel=(j == 0))
                fig.colorbar(im, ax=ax)
                if j == 0:
                    ax.annotate(PRETTY_BB.get(bb, bb), xy=(0, 0.5), xytext=(-0.22, 0.5),
                                xycoords="axes fraction", textcoords="axes fraction",
                                rotation=90, va="center", ha="center",
                                fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{sc}_overview.png"), dpi=args.dpi,
                    bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

        iso = iso_pairs(df, cols)
        iso.insert(0, "scenario", sc)
        all_iso.append(iso)
        print(f"[{sc}] {len(cols)} metrics, {len(alphas)}x{len(deltas)} grid -> {out}")

    if all_iso:
        iso = pd.concat(all_iso, ignore_index=True)
        iso.to_csv(os.path.join(out, "iso_pairs.csv"), index=False)
        print(f"iso pairs -> {os.path.join(out, 'iso_pairs.csv')}")


if __name__ == "__main__":
    main()
