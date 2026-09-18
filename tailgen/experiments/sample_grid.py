"""A plain NxN grid of one model's samples, for counting defects by eye.

WHY THIS IS NOT panel_inversion.py. That figure draws the ENDS of a ranking -- the
worst tau and the median band -- which is the right picture for what a tail metric
aggregates and the wrong one for "how often does this generator draw a hand with
the wrong number of fingers". A rate needs an UNSELECTED sample, so this takes the
first ``--n`` rows of the index, which are seeds 0..n-1: chosen before any score
existed, and therefore uniform in everything the scores could sort on.

NOTHING IS REGENERATED. The PNGs generate_zoo.py embedded are read off disk, so a
cell of the grid is a row of the feature matrix and of the A_knn score vector. The
mapping is written next to the figure: grid <cell, row, col> -> row, seed, file.

    python tailgen/experiments/sample_grid.py --out output/model_zoo_hands5k \\
        --models adm-hands128 ldm-hands5k --n 100

Outputs, per model::

    <fig-out>/grid_<model>_n<N>.png     cols x rows cells, each labelled with its index
    <fig-out>/grid_<model>_n<N>.csv     cell, row, col, feature row, seed, image path
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def grid(out: str, model: str, n: int, cols: int, gap: int, label: bool):
    ix = pd.read_csv(os.path.join(out, f"index_{model}.csv")).head(n)
    if len(ix) < n:
        raise SystemExit(f"{model}: only {len(ix)} samples available, asked for {n}")
    im0 = Image.open(os.path.join(out, ix.at[0, "image"]))
    w, h = im0.size
    rows = int(np.ceil(n / cols))
    canvas = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap),
                       (150, 150, 150))
    draw = ImageDraw.Draw(canvas)
    records = []
    for k in range(n):
        r, c = divmod(k, cols)
        x, y = gap + c * (w + gap), gap + r * (h + gap)
        canvas.paste(Image.open(os.path.join(out, ix.at[k, "image"])).convert("RGB"), (x, y))
        if label:
            # Top-left corner of a hands sample is background, so the index sits on
            # empty pixels rather than over the thing being counted.
            draw.text((x + 3, y + 2), str(k), fill=(120, 120, 120))
        records.append({"cell": k, "grid_row": r, "grid_col": c, "row": int(ix.at[k, "row"]),
                        "seed": int(ix.at[k, "seed"]), "image": ix.at[k, "image"]})
    return canvas, pd.DataFrame(records)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(REPO, "output", "08_hands_eval"))
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--gap", type=int, default=2, help="Pixels between cells.")
    p.add_argument("--no-label", action="store_true", help="Draw no cell indices.")
    p.add_argument("--fig-out", default=None, help="Default: <out>/grids.")
    args = p.parse_args()

    fig_out = args.fig_out or os.path.join(args.out, "grids")
    os.makedirs(fig_out, exist_ok=True)
    for m in args.models:
        canvas, idx = grid(args.out, m, args.n, args.cols, args.gap, not args.no_label)
        base = os.path.join(fig_out, f"grid_{m}_n{args.n}")
        canvas.save(base + ".png")
        idx.to_csv(base + ".csv", index=False)
        print(f"[grid] {m}: {args.n} samples (seeds {idx.seed.min()}-{idx.seed.max()}), "
              f"{canvas.size[0]}x{canvas.size[1]} -> {base}.png", flush=True)


if __name__ == "__main__":
    main()
