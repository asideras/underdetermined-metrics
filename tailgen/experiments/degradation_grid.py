"""The compact degradation figure: a 2x2 of families, each a 2x2 of levels.

One image, four families, four levels each, in a block that fits \\linewidth
without the reader having to squint at a sixteen-column strip.

Inside each family's block:

    original        worst level
    intermediate    intermediate

The two extremes sit on the top row so the comparison the figure exists to make
is immediate, and the two intermediate levels sit below to show it is a
continuum rather than a jump. Every level drawn is one the grid was actually
swept on -- the intermediates are picked by index from the family's own level
list, never interpolated.

    python tailgen/experiments/degradation_grid.py
    python tailgen/experiments/degradation_grid.py --scenario ood-scenes --index 43
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.data.registry import PAIRS, get_dataset
from tailgen.degradation import degrade, get_family, list_families
from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
from tailgen.materialize import materialize

ROW_LABEL = {"elastic": "elastic distortion", "noise": "Gaussian noise",
             "blur": "Gaussian blur", "jpeg": "JPEG"}


def pick_levels(fam, n: int = 4):
    """``n`` levels spanning the axis, endpoints included, by INDEX.

    Returned in display order: original, worst, then the intermediates in
    increasing strength.
    """
    lv = list(fam.levels)
    idx = sorted({round(i * (len(lv) - 1) / (n - 1)) for i in range(n)})
    chosen = [lv[i] for i in idx]
    mids = chosen[1:-1]
    return [chosen[0], chosen[-1]] + mids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="ood-faces", choices=sorted(PAIRS))
    p.add_argument("--families", nargs="+",
                   default=["elastic", "noise", "blur", "jpeg"], choices=list_families())
    p.add_argument("--index", type=int, default=38, help="Image of the batch to show.")
    p.add_argument("--batch", type=int, default=48,
                   help="Batch the image is degraded in; hold it fixed for reproducibility.")
    p.add_argument("--split", default="train")
    p.add_argument("--canonical_mode", default=None, choices=["crop", "stretch"],
                   help="Default: the scenario's own mode.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--width", type=float, default=7.0,
                   help="Figure width in inches. Set it to the text width.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", default=os.path.join(
        REPO, "output", "10_supporting_figures", "degradation", "families_grid.png"))
    args = p.parse_args()

    size = CANONICAL_SIZES[args.scenario]
    cmode = args.canonical_mode or canonical_mode_for(args.scenario)
    ds = get_dataset(PAIRS[args.scenario].inlier, split=args.split)
    imgs = materialize(ds, canonical_size=size, n=args.batch, offset=0,
                       canonical_mode=cmode, seed=args.seed, num_workers=2, verbose=False)
    if not 0 <= args.index < len(imgs):
        raise SystemExit(f"--index {args.index} outside the batch of {len(imgs)}")

    blocks = []
    for name in args.families:
        fam = get_family(name)
        cells = []
        for d in pick_levels(fam):
            # Re-seeded per level, as cache_features.py does it: the level scales
            # one realisation rather than drawing a new one.
            g = torch.Generator(device=args.device).manual_seed(args.seed)
            out = degrade(imgs, float(d), family=fam.name, res=size,
                          device=args.device, generator=g)
            cells.append((float(d), out[args.index]))
        blocks.append((fam, cells))
        print(f"[grid/{fam.name}] " + "  ".join(
            ("original" if d == 0 else f"{d:g}{fam.axis_suffix}") for d, _ in cells),
            flush=True)

    fig = plt.figure(figsize=(args.width, args.width * 1.06))
    # Outer 2x2 of families, generously spaced so the blocks read as four
    # separate panels; inner 2x2 tight so each block reads as one unit.
    outer = fig.add_gridspec(2, 2, wspace=0.09, hspace=0.18,
                             left=0.012, right=0.988, top=0.935, bottom=0.012)
    for b, (fam, cells) in enumerate(blocks):
        r, c = divmod(b, 2)
        inner = outer[r, c].subgridspec(2, 2, wspace=0.03, hspace=0.16)
        for k, (d, img) in enumerate(cells):
            ax = fig.add_subplot(inner[divmod(k, 2)])
            ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            lab = "original" if d == 0 else f"$\\delta$ = {d:g}{fam.axis_suffix}"
            ax.set_title(lab, fontsize=7, pad=1.8,
                         fontweight="bold" if d == 0 else "normal")
            for s in ax.spines.values():
                s.set_linewidth(0.6)
        # The family name sits over its own block, not in a shared legend, so a
        # block cut out of the figure still says what it is.
        pos = outer[r, c].get_position(fig)
        fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.030,
                 ROW_LABEL.get(fam.name, fam.name), ha="center", va="bottom",
                 fontsize=10, fontweight="bold")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
