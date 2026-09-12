"""Teaser figure: a generator can win every mean-based metric and still have the worse tail.

WHAT THE READER SHOULD GET WITHOUT READING THE PAPER

    StyleGAN2   typical: fine      most anomalous: not faces     wins FD, P, D, C, mean
    DDPM        typical: fine      most anomalous: still faces   wins CVaR only

and, in the right panel, WHY the numbers disagree: the two per-sample score
distributions cross. StyleGAN2 has the better bulk and the heavier tail, so any
statistic that averages over the whole set prefers it, and the statistic that
averages over the worst 1% does not.

WHY THIS PAIR

It is the cleanest inversion in ``output/model_zoo/inversions.csv``: in DINOv2
space FD, precision, density, coverage and even the MEAN of the very same A_knn
score all rank StyleGAN2 (psi=1) first, and CVaR_0.01 ranks DDPM first, with
bootstrap support 1.000. StyleGAN2 vs LDM is also an inversion but reaches only
0.94. Recall is the one baseline that prefers DDPM; it measures coverage of the
real data, not failure rate, and the caption says so rather than the table
hiding it.

NOTHING IS SELECTED

Both image blocks are deterministic slices of the per-sample ranking the table
aggregates: the ``n`` most anomalous samples, and ``n`` consecutive samples from
the median. No seed, no draw, nothing to declare. Every drawn row is written to
``teaser_index.csv``.

    python experiments/plot_teaser.py
    -> figures/teaser.{pdf,png}, output/model_zoo/teaser_index.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aggregation_2x2 import cvar

A_COLOR, B_COLOR, REAL_COLOR = "#c8412b", "#2b6cb0", "0.45"

#: (column, header, +1 if higher is better)
COLUMNS = [("fd", r"FD$\downarrow$", -1),
           ("precision", r"Prec.$\uparrow$", +1),
           ("density", r"Dens.$\uparrow$", +1),
           ("coverage", r"Cov.$\uparrow$", +1),
           ("knn_mean", r"mean$\downarrow$", -1),
           ("knn_cvar_t{tau:.2f}", r"CVaR$_{{{tau:g}}}\downarrow$", -1)]


def load(out: str, m: str, backbone: str):
    s = np.load(os.path.join(out, "scores", f"{m}_{backbone}.npy"))
    ix = pd.read_csv(os.path.join(out, f"index_{m}.csv")).set_index("row")
    return s, ix


def ccdf(ax, s, color, label, ls="-", lw=1.6):
    x = np.sort(s)[::-1]
    y = np.arange(1, len(x) + 1) / len(x)
    ax.plot(x, y, color=color, ls=ls, lw=lw, label=label)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--A", default="stylegan2-psi1", help="The model the means prefer.")
    p.add_argument("--B", default="ddpm-celebahq", help="The model the tail prefers.")
    p.add_argument("--label-A", default=r"StyleGAN2")
    p.add_argument("--label-B", default=r"DDPM")
    p.add_argument("--backbone", default="dinov2")
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--n", type=int, default=4, help="Images per block.")
    p.add_argument("--width", type=float, default=6.9, help="Figure width, inches.")
    p.add_argument("--out", default=os.path.join(REPO, "output", "model_zoo"))
    p.add_argument("--fig-out", default=os.path.join(REPO, "figures"))
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams.update({"font.size": 7.5, "mathtext.fontset": "cm",
                         "font.family": "serif", "axes.linewidth": 0.6})

    met = pd.read_csv(os.path.join(args.out, "metrics.csv"),
                      float_precision="round_trip")
    met = met[met["backbone"] == args.backbone].set_index("model")
    ref = np.load(os.path.join(args.out, "scores", f"real_{args.backbone}.npy"))

    models = [(args.A, args.label_A, A_COLOR), (args.B, args.label_B, B_COLOR)]
    data = {m: load(args.out, m, args.backbone) for m, _, _ in models}

    # The table's CVaR must be the statistic of the vectors drawn here, or the
    # picture and the numbers are about different things.
    tk = f"knn_cvar_t{args.tau:.2f}"
    for m, _, _ in models:
        s = data[m][0]
        got = cvar(s, args.tau) / cvar(ref, args.tau)
        assert np.isclose(got, met.at[m, tk], rtol=1e-9), (m, got, met.at[m, tk])

    n = args.n
    lab_w, head_h, tab_h, row_gap = 0.22, 0.20, 0.52, 0.12
    cell = (args.width * 0.645 - lab_w) / (2 * n + 0.35)   # image side, inches
    gap = 0.35 * cell
    img_w = lab_w + 2 * n * cell + gap
    img_h = head_h + 2 * cell + row_gap
    fig_h = img_h + tab_h
    W = args.width
    fig = plt.figure(figsize=(W, fig_h))

    def ax_at(x, y, w, h):  # inches from bottom-left
        return fig.add_axes([x / W, y / fig_h, w / W, h / fig_h])

    records = []
    for r, (m, label, color) in enumerate(models):
        s, ix = data[m]
        order = np.argsort(-s, kind="stable")
        mid = len(order) // 2
        blocks = [("median", order[mid:mid + n]), ("most_anomalous", order[:n])]
        y0 = tab_h + (1 - r) * (cell + row_gap)
        for b, (tag, rows) in enumerate(blocks):
            x0 = lab_w + b * (n * cell + gap)
            for j, row in enumerate(rows):
                ax = ax_at(x0 + j * cell + 0.01, y0, cell - 0.02, cell - 0.02)
                img = Image.open(os.path.join(args.out, ix.at[int(row), "image"]))
                ax.imshow(np.asarray(img), interpolation="lanczos")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                records.append({"model": m, "bucket": tag, "rank": int(np.where(order == row)[0][0]),
                                "row": int(row), "seed": int(ix.at[int(row), "seed"]),
                                "knn_score": float(s[int(row)]),
                                "image": ix.at[int(row), "image"]})
            if b == 1:
                # A thin frame in the model's colour ties the block to its curve.
                fr = ax_at(x0 + 0.005, y0 - 0.005, n * cell - 0.01, cell - 0.01)
                fr.set_xticks([]); fr.set_yticks([]); fr.patch.set_alpha(0)
                for sp in fr.spines.values():
                    sp.set_color(color); sp.set_linewidth(1.2)
        fig.text((lab_w * 0.45) / W, (y0 + cell / 2) / fig_h, label, rotation=90,
                 ha="center", va="center", color=color, fontsize=7.5, weight="bold")

    top = tab_h + 2 * cell + row_gap
    fig.text((lab_w + n * cell / 2) / W, (top + 0.06) / fig_h,
             "typical samples (median)", ha="center", va="bottom", fontsize=8)
    fig.text((lab_w + n * cell + gap + n * cell / 2) / W, (top + 0.06) / fig_h,
             f"most anomalous samples (of {len(data[args.A][0]):,})",
             ha="center", va="bottom", fontsize=8)

    # ------------------------------------------------------------ the table
    cols = [(c.format(tau=args.tau), h.format(tau=args.tau), sgn) for c, h, sgn in COLUMNS]
    tx = ax_at(lab_w, 0.02, 2 * n * cell + gap, tab_h - 0.08)
    tx.axis("off")
    name_w = 0.17   # the model-name column needs more room than a number
    xs = np.concatenate([[0.0], name_w + (np.arange(len(cols)) + 0.5)
                         * (1 - name_w) / len(cols)])
    ys = [0.80, 0.47, 0.14]
    for k, (c, h, sgn) in enumerate(cols):
        tx.text(xs[k + 1], ys[0], h, ha="center", va="center",
                weight="bold" if k == len(cols) - 1 else "normal")
    tx.axhline(0.64, color="0.3", lw=0.5)
    tx.axvline((xs[-1] + xs[-2]) / 2, ymin=0.0, ymax=1.0, color="0.3", lw=0.5)
    for r, (m, label, color) in enumerate(models):
        tx.text(xs[0], ys[r + 1], label, ha="left", va="center", color=color, weight="bold")
        for k, (c, h, sgn) in enumerate(cols):
            v = met.at[m, c]
            other = met.at[models[1 - r][0], c]
            win = sgn * (v - other) > 0
            fmt = "{:.1f}" if c == "fd" else "{:.3f}"
            tx.text(xs[k + 1], ys[r + 1], fmt.format(v), ha="center", va="center",
                    weight="bold" if win else "normal",
                    color=color if win else "0.35")
    tx.set_xlim(0, 1); tx.set_ylim(0, 1)

    # ------------------------------------------------------------ the mechanism
    px = img_w + 0.55
    pw = W - px - 0.08
    ax = ax_at(px, 0.36, pw, fig_h - 0.36 - 0.24)
    ccdf(ax, ref, REAL_COLOR, "real CelebA-HQ", ls="--", lw=1.1)
    for m, label, color in models:
        ccdf(ax, data[m][0], color, label)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.2)
    lo = np.quantile(np.concatenate([data[m][0] for m, _, _ in models]), 0.02)
    ax.set_xlim(lo, max(s.max() for s, _ in data.values()) * 1.01)
    ax.axhline(args.tau, color="0.2", lw=0.6, ls=":")
    ax.fill_between(ax.get_xlim(), 1e-4, args.tau, color="0.85", zorder=0, lw=0)
    ax.text(ax.get_xlim()[0] + 0.02 * np.ptp(ax.get_xlim()), args.tau * 0.7,
            f"worst {100*args.tau:g}%: the window CVaR averages", va="top", ha="left",
            fontsize=6.3, color="0.25")
    ax.set_title("same score, crossing tails", fontsize=8, pad=3)
    ax.set_xlabel(r"per-sample distance to real data, $A_{knn}$", labelpad=1)
    ax.set_ylabel("fraction of samples farther", labelpad=1)
    ax.tick_params(length=2, pad=1.5, labelsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    # Lower left is the one region no curve enters: every curve is still near 1
    # at small distances and only reaches 1e-3 far to the right.
    ax.legend(loc="lower left", frameon=False, fontsize=6.5, handlelength=1.8,
              borderaxespad=0.3)

    os.makedirs(args.fig_out, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(args.fig_out, f"teaser.{ext}")
        fig.savefig(path, dpi=300)
        print(f"[teaser] -> {path}", flush=True)
    plt.close(fig)
    idx = os.path.join(args.out, "teaser_index.csv")
    pd.DataFrame(records).to_csv(idx, index=False)
    print(f"[teaser] {len(records)} drawn samples -> {idx}", flush=True)


if __name__ == "__main__":
    main()
