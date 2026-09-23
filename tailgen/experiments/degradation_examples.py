"""Render original -> degraded strips so the degradation can be eyeballed.

The elastic warp is only a valid model of "poor fidelity" if it keeps the
CONTENT and loses the QUALITY: a warped church must still be a church, or the
sweep is measuring contamination twice over and the whole experiment collapses.
That is a judgement no scalar can make, so this writes the images out.

One figure per scenario, rows = sample images, columns = the degradation levels
actually swept, annotated with the `s` each `delta` resolves to at that
scenario's resolution. Plus one strip of the scenario's OOD images, which is
what the contamination axis mixes in.

Plus the paper's `delta_examples.png`: one row of each `--strip` scenario's
figure, stacked. It is cut from the same warped batch rather than
re-warped, because the noise an image receives depends on the size of the batch
it is warped in -- a separate one-image warp would draw a different field.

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
from tailgen.degradation import default_sigma, degrade_uint8, displacement_pct, s_for_pct
from tailgen.features.preprocess import CANONICAL_SIZES
from tailgen.materialize import materialize


def _show(ax, img_chw: torch.Tensor) -> None:
    ax.imshow(img_chw.permute(1, 2, 0).numpy())
    ax.set_xticks([])
    ax.set_yticks([])


def degraded_columns(scenario: str, args):
    """``[(delta, s, uint8 batch)]``: the first ``n_examples`` inliers at every level."""
    size = CANONICAL_SIZES[scenario]
    sigma = default_sigma(size)
    deltas = sorted(set(float(d) for d in args.deltas))
    if 0.0 not in deltas:
        deltas = [0.0] + deltas

    ds = get_dataset(PAIRS[scenario].inlier, split=args.split)
    imgs = materialize(ds, canonical_size=size, n=args.n_examples, offset=args.offset,
                       canonical_mode=args.canonical_mode, seed=args.seed,
                       num_workers=2, verbose=False)

    cols = []
    for d in deltas:
        s = s_for_pct(d, size, sigma)
        g = torch.Generator(device=args.device).manual_seed(args.seed + 1000 * deltas.index(d))
        cols.append((d, s, degrade_uint8(imgs, s, sigma=sigma, device=args.device, generator=g)))
    return cols


def scenario_figure(scenario: str, cols, args) -> str:
    pair = PAIRS[scenario]
    size = CANONICAL_SIZES[scenario]
    sigma = default_sigma(size)

    n_r, n_c = args.n_examples, len(cols)
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.7 * n_c, 1.75 * n_r), squeeze=False)
    for j, (d, s, batch) in enumerate(cols):
        for i in range(n_r):
            _show(axes[i][j], batch[i])
        head = "original" if d == 0 else f"$\\delta$ = {d:g}%"
        axes[0][j].set_title(f"{head}\n$s$ = {s:.1f}", fontsize=9,
                             fontweight="bold" if d == 0 else "normal")
    fig.suptitle(
        f"Scenario {scenario}: {pair.inlier} at {size}x{size}, elastic warp "
        f"($\\sigma$ = {sigma:.1f} px = {100*sigma/size:.1f}% of width)\n"
        "Content must survive: a warped image is the SAME object, lower fidelity.",
        fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94 if n_r > 2 else 0.88))
    path = os.path.join(args.out, f"{scenario}_degradation.png")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # what the contamination axis actually mixes in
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
    fig.savefig(os.path.join(args.out, f"{scenario}_ood.png"), dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[{scenario}] {size}x{size} sigma={sigma:.2f}px | " +
          "  ".join(f"d={d:g}%->s={s:.1f}(check {displacement_pct(s, size, sigma):.2f}%)"
                    for d, s, _ in cols), flush=True)
    return path


def delta_strip(columns: dict, args) -> str:
    """One row per (scenario, image index) key; the level headings on the top row only."""
    rows, picks = list(columns.values()), [k for _, k in columns]
    n_r, n_c = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.7 * n_c, 1.55 * n_r), squeeze=False)
    for i, cols in enumerate(rows):
        for j, (_, _, batch) in enumerate(cols):
            _show(axes[i][j], batch[picks[i]])
    for j, (d, _, _) in enumerate(rows[0]):
        axes[0][j].set_title("original" if d == 0 else f"$\\delta$ = {d:g}%", fontsize=9,
                             fontweight="bold" if d == 0 else "normal")
    fig.tight_layout()
    path = os.path.join(args.out, "delta_examples.png")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenarios", nargs="+", default=["ood-faces", "ood-scenes", "attribute-bald", "count-shapes"])
    p.add_argument("--strip", nargs="*", default=["ood-faces:2", "ood-scenes", "count-shapes"],
                   help="Scenarios stacked into delta_examples.png, each optionally "
                        "`:k` for row k of its strip (default 0); none to skip it.")
    p.add_argument("--deltas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 6.0, 8.0])
    p.add_argument("--n_examples", type=int, default=4)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--split", default="train")
    p.add_argument("--ood_split", default=None)
    p.add_argument("--canonical_mode", default="crop", choices=["crop", "stretch"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--out", default="./figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    strip = [(sc, int(k or 0)) for sc, _, k in (x.partition(":") for x in args.strip)]
    columns = {sc: degraded_columns(sc, args)
               for sc in dict.fromkeys(args.scenarios + [sc for sc, _ in strip])}
    for sc in args.scenarios:
        scenario_figure(sc, columns[sc], args)
    if args.strip:
        delta_strip({(sc, k): columns[sc] for sc, k in strip}, args)
    print(f"figures -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
