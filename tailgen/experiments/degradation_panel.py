"""One image, all four degradation families, every level: the paper's single panel.

Replaces four separate per-family strips with one figure. Rows are the families,
columns are that family's OWN registered levels -- the same values the
underdetermination grid is swept on, so a column here is a column there.

The axes carry different level counts -- 11 for elastic and noise, 9 for blur
and JPEG -- so the rows are ragged by default, LEFT-aligned on delta = 0 so the
identity lines up down the figure. ``--n_levels 9`` truncates every row to its
first nine levels, which squares the figure off at the cost of not showing the
elastic and noise axes to their top. That is a presentation choice and the
caption has to declare it: the two axes still RUN to 5% in the experiment.

The whole figure is self-labelling: the family on the left of each row, that
row's delta above each cell. Nothing is left for the caption to assert, so the
caption cannot go stale if a row is reordered or dropped.

The image is cut from a degraded BATCH rather than degraded alone, because the
noise an image receives depends on the batch it is drawn in. ``--batch`` must
therefore be held fixed for a figure to be reproducible; it does not have to
match the cache, which degrades in chunks of 256 and so draws a different field
again. Nothing here feeds a metric -- this figure is for the eye.

    python tailgen/experiments/degradation_panel.py
    python tailgen/experiments/degradation_panel.py --scenario ood-scenes --index 0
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

# Short enough to sit in a rotated row label without shrinking the cells.
ROW_LABEL = {"elastic": "elastic distortion", "noise": "Gaussian noise",
             "blur": "Gaussian blur", "jpeg": "JPEG"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="ood-faces", choices=sorted(PAIRS))
    p.add_argument("--families", nargs="+", default=["elastic", "noise", "blur", "jpeg"],
                   choices=list_families())
    p.add_argument("--index", type=int, default=2,
                   help="Which image of the materialised batch to show. The default "
                        "is the face the per-family strips already use.")
    p.add_argument("--batch", type=int, default=16,
                   help="Batch the image is degraded in. Changing it changes the "
                        "noise realisation, so hold it fixed for a reproducible figure.")
    p.add_argument("--n_levels", type=int, default=None,
                   help="Show N levels per family so every row has the same number of "
                        "columns. With --spread they are taken evenly across the whole "
                        "axis; without it, the first N, which does not reach the top.")
    p.add_argument("--spread", action="store_true",
                   help="Pick the N levels evenly across each family's axis, always "
                        "including delta=0 and the top level. Every value chosen is a "
                        "real swept level -- nothing is interpolated.")
    p.add_argument("--split", default="train")
    p.add_argument("--canonical_mode", default=None, choices=["crop", "stretch"],
                   help="Default: the scenario's own mode, so the panel shows the "
                        "same framing the experiment degraded. Hardcoding 'crop' "
                        "would silently re-frame the 'stretch' scenarios.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cell", type=float, default=1.15, help="Inches per image.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", default=os.path.join(
        REPO, "output", "10_supporting_figures", "degradation", "families_panel.png"))
    args = p.parse_args()

    size = CANONICAL_SIZES[args.scenario]
    cmode = args.canonical_mode or canonical_mode_for(args.scenario)
    ds = get_dataset(PAIRS[args.scenario].inlier, split=args.split)
    imgs = materialize(ds, canonical_size=size, n=args.batch, offset=0,
                       canonical_mode=cmode, seed=args.seed,
                       num_workers=2, verbose=False)
    if not 0 <= args.index < len(imgs):
        raise SystemExit(f"--index {args.index} outside the batch of {len(imgs)}")

    rows = []
    for name in args.families:
        fam = get_family(name)
        levels = fam.levels
        if args.n_levels and args.n_levels < len(levels):
            if args.spread:
                # Evenly spaced INDICES into the real level list, endpoints
                # included, so the columns span the axis and every one of them
                # is a level the grid was actually swept on.
                idx = [round(i * (len(levels) - 1) / (args.n_levels - 1))
                       for i in range(args.n_levels)]
                levels = [levels[i] for i in sorted(set(idx))]
            else:
                levels = levels[:args.n_levels]
        cells = []
        for d in levels:
            # Re-seeded identically per level, as cache_features.py does it: the
            # level scales ONE realisation, so a step along the axis changes the
            # strength of the degradation and not its draw.
            g = torch.Generator(device=args.device).manual_seed(args.seed)
            out = degrade(imgs, float(d), family=fam.name, res=size,
                          device=args.device, generator=g)
            cells.append((float(d), out[args.index]))
        rows.append((fam, cells))
        print(f"[panel/{fam.name}] {len(cells)} levels: "
              + " ".join(f"{d:g}{fam.axis_suffix}" for d, _ in cells), flush=True)

    n_r = len(rows)
    n_c = max(len(c) for _, c in rows)
    fig, axes = plt.subplots(n_r, n_c, figsize=(args.cell * n_c, args.cell * n_r),
                             squeeze=False)
    for r, (fam, cells) in enumerate(rows):
        for j in range(n_c):
            ax = axes[r][j]
            if j >= len(cells):
                ax.axis("off")          # a level this family does not have
                continue
            d, img = cells[j]
            ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            # Every row carries its own level labels: the four axes are in four
            # different units, so one shared header row would be wrong for three
            # of them.
            ax.set_title("original" if d == 0 else fam.axis_label(d), fontsize=7,
                         fontweight="bold" if d == 0 else "normal", pad=2.5)
        axes[r][0].set_ylabel(ROW_LABEL.get(fam.name, fam.name), fontsize=8.5,
                              fontweight="bold", labelpad=4)

    # hspace scales with the cell: a fixed fraction that looks right for 1.15in
    # cells leaves a gutter you could park in at 2.4in.
    fig.subplots_adjust(wspace=0.04, hspace=0.26 / max(args.cell, 0.5),
                        left=0.035, right=0.995, top=0.955, bottom=0.005)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
