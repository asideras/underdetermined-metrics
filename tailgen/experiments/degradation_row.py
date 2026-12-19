"""The compact degradation figure: the original, then each family at two levels.

    original | elastic warp | Gaussian noise | Gaussian blur | JPEG
             |   top level  |   top level    |   top level   | top level
             | intermediate |  intermediate  |  intermediate | intermediate

Five columns, so each cell is large enough to read at \\linewidth, and the
question the figure answers is the only one it asks: at the strongest
degradation the experiment applies -- and at half of it -- is this still the
same scene? The original is drawn once, spanning both rows, because it is the
shared reference for them.

Every level shown is one the grid was swept on. The intermediate is the middle
entry of that family's own level list, not a round number chosen for the figure.

Pass several --index values to get one row per image (top level only), which is
how to choose the image without rendering several figures.

    python tailgen/experiments/degradation_row.py --index 44
    python tailgen/experiments/degradation_row.py --index 44 --rows 1   # top only
    python tailgen/experiments/degradation_row.py --index 44 34 24 9    # chooser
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

TITLE = {"elastic": "elastic distortion", "noise": "Gaussian noise",
         "blur": "Gaussian blur", "jpeg": "JPEG"}


def _frame(ax, on: bool = True) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(on)
        s.set_linewidth(0.6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="ood-faces", choices=sorted(PAIRS))
    p.add_argument("--families", nargs="+",
                   default=["elastic", "noise", "blur", "jpeg"], choices=list_families())
    p.add_argument("--index", type=int, nargs="+", default=[44],
                   help="One index is the paper figure; several gives a chooser.")
    p.add_argument("--rows", type=int, default=2, choices=[1, 2],
                   help="2 adds the intermediate-level row below the top-level row.")
    p.add_argument("--batch", type=int, default=48,
                   help="Batch the image is degraded in; hold it fixed for reproducibility.")
    p.add_argument("--split", default="train")
    p.add_argument("--canonical_mode", default=None, choices=["crop", "stretch"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--width", type=float, default=7.0, help="Figure width in inches.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", default=os.path.join(
        REPO, "output", "10_supporting_figures", "degradation", "families_row.png"))
    args = p.parse_args()

    size = CANONICAL_SIZES[args.scenario]
    cmode = args.canonical_mode or canonical_mode_for(args.scenario)
    ds = get_dataset(PAIRS[args.scenario].inlier, split=args.split)
    imgs = materialize(ds, canonical_size=size, n=args.batch, offset=0,
                       canonical_mode=cmode, seed=args.seed, num_workers=2, verbose=False)
    bad = [i for i in args.index if not 0 <= i < len(imgs)]
    if bad:
        raise SystemExit(f"--index {bad} outside the batch of {len(imgs)}")

    chooser = len(args.index) > 1
    n_lv = 1 if chooser else args.rows

    # Degrade the whole batch once per (family, level). Top level first, then
    # the middle entry of the family's own list.
    cols = []
    for name in args.families:
        fam = get_family(name)
        lv = list(fam.levels)
        want = [float(lv[-1])] + ([float(lv[(len(lv) - 1) // 2])] if n_lv > 1 else [])
        per = []
        for d in want:
            # Re-seeded as cache_features.py does it: the level scales ONE
            # realisation, so the two rows differ in strength, not in draw.
            g = torch.Generator(device=args.device).manual_seed(args.seed)
            per.append((d, degrade(imgs, d, family=fam.name, res=size,
                                   device=args.device, generator=g)))
        cols.append((fam, per))
        print(f"[row/{fam.name}] " + "  ".join(f"{d:g}{fam.axis_suffix}" for d, _ in per),
              flush=True)

    n_c = len(cols) + 1
    cell = args.width / n_c

    if chooser:
        fig, axes = plt.subplots(len(args.index), n_c,
                                 figsize=(args.width, cell * len(args.index) * 1.02),
                                 squeeze=False)
        for r, idx in enumerate(args.index):
            axes[r][0].imshow(imgs[idx].permute(1, 2, 0).numpy())
            _frame(axes[r][0])
            axes[r][0].set_ylabel(f"#{idx}", fontsize=9, fontweight="bold")
            if r == 0:
                axes[r][0].set_title("original", fontsize=8, fontweight="bold", pad=3)
            for c, (fam, per) in enumerate(cols, start=1):
                d, batch = per[0]
                axes[r][c].imshow(batch[idx].permute(1, 2, 0).numpy())
                _frame(axes[r][c])
                if r == 0:
                    axes[r][c].set_title(
                        f"{TITLE.get(fam.name, fam.name)}\n$\\delta$ = {d:g}"
                        f"{fam.axis_suffix}", fontsize=8, pad=3)
        fig.subplots_adjust(wspace=0.035, hspace=0.05, left=0.02, right=0.995,
                            top=0.93, bottom=0.01)
    else:
        idx = args.index[0]
        fig = plt.figure(figsize=(args.width, cell * n_lv * 1.02))
        # hspace has to clear the lower row's own title, which sits between the
        # two rows rather than above the figure.
        gs = fig.add_gridspec(n_lv, n_c, wspace=0.035,
                              hspace=0.07 if n_lv == 1 else 0.20,
                              left=0.01, right=0.995,
                              top=0.80 if n_lv == 1 else 0.86, bottom=0.01)
        # The original is drawn ONCE, vertically centred across the level rows:
        # it is the reference for all of them, and a second copy would imply
        # there is an "original at the intermediate level". It gets its own
        # axes sized to a single cell rather than a spanning one, because a
        # spanning axes letterboxes the square image and strands its title.
        top_pos = gs[0, 0].get_position(fig)
        bot_pos = gs[n_lv - 1, 0].get_position(fig)
        h = top_pos.height
        ax0 = fig.add_axes([top_pos.x0, (bot_pos.y0 + top_pos.y1) / 2 - h / 2,
                            top_pos.width, h])
        ax0.imshow(imgs[idx].permute(1, 2, 0).numpy())
        _frame(ax0)
        ax0.set_title("original", fontsize=8.5, fontweight="bold", pad=3)
        for c, (fam, per) in enumerate(cols, start=1):
            for r, (d, batch) in enumerate(per):
                ax = fig.add_subplot(gs[r, c])
                ax.imshow(batch[idx].permute(1, 2, 0).numpy())
                _frame(ax)
                # The family is named once, on the top row; the row below needs
                # only its level, since the column already says which family.
                ax.set_title(
                    (f"{TITLE.get(fam.name, fam.name)}\n$\\delta$ = {d:g}{fam.axis_suffix}"
                     if r == 0 else f"$\\delta$ = {d:g}{fam.axis_suffix}"),
                    fontsize=8.5 if r == 0 else 8, pad=3)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
