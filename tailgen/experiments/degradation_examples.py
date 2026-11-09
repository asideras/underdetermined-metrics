"""Render original -> degraded strips so the degradation can be eyeballed.

A degradation is only a valid model of "poor fidelity" if it keeps the CONTENT
and loses the QUALITY: a warped church must still be a church, or the sweep is
measuring contamination twice over and the whole experiment collapses. That is
a judgement no scalar can make, so this writes the images out.

Works for every family in ``tailgen/degradation.py`` -- the elastic warp and the
three alternatives a reviewer asks about (noise, blur, JPEG) -- via
``--degradation``. The level axis defaults to that family's own registered
levels, because the four axes are in four different units (see the FAMILIES
table) and a level list is only meaningful alongside its family.

One figure per scenario, rows = sample images, columns = the degradation levels
actually swept, annotated with the internal parameter each level resolves to at
that scenario's resolution (``s`` for the warp, ``sigma`` for noise and blur,
``q`` for JPEG) and with the mean PSNR of the column. PSNR is the one currency
the four families share, so it is what makes "noise at 4%" and "JPEG at q=68"
comparable.

Plus the paper's strip (``delta_examples.png`` for the warp,
``<family>_examples.png`` otherwise): one row of each ``--strip`` scenario's
figure, stacked. It is cut from the same degraded batch rather than
re-degraded, because the noise an image receives depends on the size of the
batch it is degraded in -- a separate one-image call would draw a different
field.

    python tailgen/experiments/degradation_examples.py --degradation noise
    python tailgen/experiments/degradation_examples.py --deltas 0 1 2 4 8 16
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
from tailgen.degradation import degrade, get_family, list_families, mean_psnr
from tailgen.features.preprocess import CANONICAL_SIZES
from tailgen.materialize import materialize


def _show(ax, img_chw: torch.Tensor) -> None:
    ax.imshow(img_chw.permute(1, 2, 0).numpy())
    ax.set_xticks([])
    ax.set_yticks([])


def degraded_columns(scenario: str, args):
    """``[(delta, psnr, uint8 batch)]``: the first ``n_examples`` inliers per level."""
    fam = get_family(args.degradation)
    size = CANONICAL_SIZES[scenario]
    deltas = sorted(set(float(d) for d in (args.deltas or fam.levels)))
    if 0.0 not in deltas:
        deltas = [0.0] + deltas

    ds = get_dataset(PAIRS[scenario].inlier, split=args.split)
    imgs = materialize(ds, canonical_size=size, n=args.n_examples, offset=args.offset,
                       canonical_mode=args.canonical_mode, seed=args.seed,
                       num_workers=2, verbose=False)

    cols = []
    for d in deltas:
        # Re-seeded identically per level, exactly as cache_features.py does it:
        # the level scales the amplitude of ONE realisation, so a step along the
        # axis changes the strength of the degradation and not its draw.
        g = torch.Generator(device=args.device).manual_seed(args.seed)
        out = degrade(imgs, d, family=fam.name, res=size, device=args.device, generator=g)
        cols.append((d, mean_psnr(imgs, out), out))
    return cols


def _col_title(fam, d: float, size: int, psnr: float) -> str:
    head = "original" if d == 0 else fam.axis_label(d)
    tail = "" if d == 0 else f"\n{psnr:.1f} dB"
    return f"{head}\n{fam.param_label(d, size)}{tail}"


def scenario_figure(scenario: str, cols, args) -> str:
    fam = get_family(args.degradation)
    pair = PAIRS[scenario]
    size = CANONICAL_SIZES[scenario]

    n_r, n_c = args.n_examples, len(cols)
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.7 * n_c, 1.75 * n_r), squeeze=False)
    for j, (d, psnr, batch) in enumerate(cols):
        for i in range(n_r):
            _show(axes[i][j], batch[i])
        axes[0][j].set_title(_col_title(fam, d, size, psnr), fontsize=8,
                             fontweight="bold" if d == 0 else "normal")
    fig.suptitle(
        f"Scenario {scenario}: {pair.inlier} at {size}x{size}, {fam.title} "
        f"($\\delta$ = {fam.unit})\n"
        "Content must survive: a degraded image is the SAME object, lower fidelity.",
        fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94 if n_r > 2 else 0.88))
    path = os.path.join(args.out, f"{scenario}_{args.suffix}.png")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[{fam.name}/{scenario}] {size}x{size} | " +
          "  ".join(f"d={d:g}{fam.axis_suffix}->"
                    f"{fam.param_label(d, size).replace('$', '')} ({psnr:.1f}dB)"
                    for d, psnr, _ in cols), flush=True)
    return path


def ood_figure(scenario: str, n_c: int, args) -> str:
    """What the contamination axis actually mixes in; independent of the family."""
    pair = PAIRS[scenario]
    size = CANONICAL_SIZES[scenario]
    ood = get_dataset(pair.ood, split=args.ood_split or args.split)
    o = materialize(ood, canonical_size=size, n=n_c, offset=0,
                    canonical_mode=args.canonical_mode, seed=args.seed,
                    num_workers=2, verbose=False)
    fig, axes = plt.subplots(1, n_c, figsize=(1.7 * n_c, 2.1), squeeze=False)
    for j in range(n_c):
        _show(axes[0][j], o[j])
    fig.suptitle(f"Scenario {scenario}: OOD pool ({pair.ood}) — mixed in at rate $\\alpha$",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path = os.path.join(args.out, f"{scenario}_ood.png")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def delta_strip(columns: dict, args) -> str:
    """One row per (scenario, image index) key; the level headings on the top row only."""
    fam = get_family(args.degradation)
    rows, picks = list(columns.values()), [k for _, k in columns]
    n_r, n_c = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.7 * n_c, 1.55 * n_r), squeeze=False)
    for i, cols in enumerate(rows):
        for j, (_, _, batch) in enumerate(cols):
            _show(axes[i][j], batch[picks[i]])
    for j, (d, _, _) in enumerate(rows[0]):
        axes[0][j].set_title("original" if d == 0 else fam.axis_label(d), fontsize=9,
                             fontweight="bold" if d == 0 else "normal")
    fig.tight_layout()
    path = os.path.join(args.out, args.strip_name)
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--degradation", default="elastic", choices=list_families(),
                   help="Which degradation family to render.")
    p.add_argument("--scenarios", nargs="+", default=["ood-faces", "ood-scenes", "attribute-bald", "count-shapes"])
    p.add_argument("--strip", nargs="*", default=["ood-faces:2", "ood-scenes", "count-shapes"],
                   help="Scenarios stacked into the paper strip, each optionally "
                        "`:k` for row k of its strip (default 0); none to skip it.")
    p.add_argument("--deltas", type=float, nargs="+", default=None,
                   help="Levels, in the family's own units. Default: its registered levels.")
    p.add_argument("--n_examples", type=int, default=4)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--split", default="train")
    p.add_argument("--ood_split", default=None)
    p.add_argument("--canonical_mode", default="crop", choices=["crop", "stretch"])
    p.add_argument("--no-ood", action="store_true",
                   help="Skip the OOD strips. They do not depend on the degradation, so "
                        "they are written for the elastic family only by default.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--out", default="./figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # The elastic family keeps its original filenames, because the paper's
    # figure directory and 10_supporting_figures.sh already name them.
    elastic = args.degradation == "elastic"
    args.suffix = "degradation" if elastic else args.degradation
    args.strip_name = "delta_examples.png" if elastic else f"{args.degradation}_examples.png"

    strip = [(sc, int(k or 0)) for sc, _, k in (x.partition(":") for x in args.strip)]
    columns = {sc: degraded_columns(sc, args)
               for sc in dict.fromkeys(args.scenarios + [sc for sc, _ in strip])}
    for sc in args.scenarios:
        scenario_figure(sc, columns[sc], args)
        if elastic and not args.no_ood:
            ood_figure(sc, len(columns[sc]), args)
    if args.strip:
        delta_strip({(sc, k): columns[sc] for sc, k in strip}, args)
    print(f"figures -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
