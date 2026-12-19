"""Appendix figure: how far each degradation family moves the embeddings.

Reads embedding_shift.csv (written by embedding_shift.py) and draws one panel
per family, three lines per panel, one per extractor.

The x axis is each family's OWN delta, in its own units, because that is what
the grids are swept on; the four panels therefore do not share an x axis and
are not meant to be read across. The y axis IS shared and is unitless: the
paired shift divided by the typical distance between two DIFFERENT images, so
0 means the extractor cannot see the degradation at all and 1 means one image
degraded has moved as far as a different sample of the pool.

    python tailgen/experiments/plot_embedding_shift.py
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.degradation import get_family

TITLE = {"elastic": "elastic distortion", "noise": "Gaussian noise",
         "blur": "Gaussian blur", "jpeg": "JPEG"}
PRETTY = {"inception": "InceptionV3", "clip": "CLIP ViT-B/32", "dinov2": "DINOv2 ViT-L/14"}
COLOR = {"inception": "#1f77b4", "clip": "#d62728", "dinov2": "#2ca02c"}
MARK = {"inception": "o", "clip": "s", "dinov2": "^"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=os.path.join(
        REPO, "output", "11_degradation_families", "embedding_shift.csv"))
    ap.add_argument("--families", nargs="+",
                    default=["elastic", "noise", "blur", "jpeg"])
    ap.add_argument("--backbones", nargs="+",
                    default=["inception", "clip", "dinov2"])
    ap.add_argument("--out", default=os.path.join(
        REPO, "output", "11_degradation_families", "embedding_shift.png"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    fams = [f for f in args.families if (df.degradation == f).any()]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.05 * len(fams), 2.9),
                             squeeze=False, sharey=True)
    for j, fam_name in enumerate(fams):
        ax = axes[0][j]
        fam = get_family(fam_name)
        s = df[df.degradation == fam_name]
        for bb in args.backbones:
            t = s[s.backbone == bb].sort_values("delta_pct")
            if t.empty:
                continue
            ax.plot(t.delta_pct, t.shift_frac, marker=MARK[bb], markersize=3.4,
                    linewidth=1.5, color=COLOR[bb], label=PRETTY.get(bb, bb))
        ax.set_title(TITLE.get(fam_name, fam_name), fontsize=10, fontweight="bold")
        ax.set_xlabel(rf"$\delta$  ({fam.unit_short})", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.set_xlim(min(fam.levels), max(fam.levels))
        ax.set_ylim(0, None)
        # No y-axis label: the quantity needs a sentence, not a cramped rotated
        # string, so the caption carries it. The tick values stay.
    # One legend for the row; the extractors are the same three everywhere.
    axes[0][0].legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
