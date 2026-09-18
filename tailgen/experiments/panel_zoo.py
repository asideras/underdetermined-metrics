"""Phase 3 of the zoo: what the anomaly scorer actually put at the top, per model.

WHY THIS FIGURE IS THE ONE THAT MATTERS

The method is a tail aggregator over a per-sample anomaly score. A table can say
CVaR moved; only this can say WHAT IT MOVED ON. If the top 1% of the ranking is
indistinguishable from the middle of it, the number is measuring noise however
cleanly it separates the models -- so the panel is not an illustration of the
result, it is the check on it, and it is drawn whether or not it flatters the
method.

WHAT IS SHOWN. For each model, two blocks of 50 samples side by side:

    left    the top 1% of the A_knn ranking -- the window CVaR_0.01 averages
    right   the top 50% -- the same ranking's ordinary half, as the control

50 sampled uniformly from the bucket rather than the bucket's own first 50: the
first 50 of the top 1% are the top 0.5%, and showing them would be answering a
question about tau = 0.005 while the caption said 0.01. The draw is seeded and
the drawn rows are written to ``panel_index.csv``, so the figure is auditable
rather than a curated selection.

DINOv2 ONLY, and that is a scope decision rather than an omission. The ranking
is a property of the feature space, so there is one panel per space and three of
them would be three different claims; DINOv2 is the backbone the main-paper
contour figure uses and the one Stein et al. (2023) report as best aligned with
human judgement of generated images. The other two spaces are in the TABLE, where
disagreement between them is the point.

THE SCORES ARE NOT RECOMPUTED. ``score_zoo.py`` saved the per-sample vector
behind every aggregate; this loads it. So the image at rank 0 is the image that
made CVaR what the table says it is, rather than an image some second, slightly
different ranking put there.

Neither are the images regenerated. ``generate_zoo.py`` wrote the exact pixels it
embedded, and ``index_<model>.csv`` maps a feature row to its PNG -- which is the
whole reason the pixels were kept: the same seed drawn at a different batch size
is measurably a different image for these samplers, so a replayed panel would not
be showing what was ranked.

Run::

    python tailgen/experiments/panel_zoo.py --out output/model_zoo

Outputs::

    <fig-out>/zoo_panel_<model>.png   one per model, two blocks side by side
    <out>/panel_index.csv           every drawn sample: bucket, rank, row, seed,
                                    score, and the PNG it came from
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_zoo import CELEBA_MODELS, get_spec

#: The two buckets, as FRACTIONS OF THE RANKING FROM THE TOP. 0.01 is the window
#: CVaR_0.01 averages, so the left block is literally the metric's own input;
#: 0.5 is the ranking's more-anomalous half, present so "the worst 1% look bad"
#: has something to be worse THAN. Without the control block the panel would show
#: 50 imperfect faces and prove nothing about the ordering.
DEFAULT_FRACTIONS = [0.01, 0.50]
BACKBONE = "dinov2"


def draw_rows(scores: np.ndarray, fraction: float, m: int, rng,
              model: str = "") -> np.ndarray:
    """``m`` row indices sampled uniformly from the top ``fraction`` of the ranking.

    A_knn is a distance to the real data, so a LARGE score is anomalous and the
    top of the ranking is the descending end. Returned in rank order (worst
    first) so the grid reads left-to-right, top-to-bottom as the ranking does.

    A bucket smaller than ``m`` is WIDENED to hold m and said so out loud. It
    happens only at small n -- at the zoo's 10000 the top 1% is exactly 100 rows
    -- but silently widening it would mean the caption said 1% while the figure
    showed something else, which is the one failure mode a sampled panel has.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")   # most anomalous first
    want = int(round(fraction * len(order)))
    if want < m:
        print(f"[panel] WARNING {model}: the top {100*fraction:g}% of {len(order)} "
              f"samples is {want} rows, fewer than the {m} asked for -- the bucket "
              f"is widened to {m}, so this block is really the top "
              f"{100*m/len(order):g}%. Raise n or lower --per-bucket.", flush=True)
    bucket = order[: max(m, want)]
    take = rng.choice(len(bucket), size=min(m, len(bucket)), replace=False)
    return bucket[np.sort(take)]


def panel(model: str, rows: dict, scores: np.ndarray, index: pd.DataFrame,
          args, path: str, stats: dict | None) -> None:
    """One model: the two buckets as adjacent grids, sharing a caption.

    Side by side and at the same cell size, because the comparison the reader is
    being asked to make is between the two blocks -- any difference in scale
    between them would be doing the arguing instead of the images.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    ncol = args.cols
    nrow = int(np.ceil(args.per_bucket / ncol))
    cell = args.cell
    # The header is a fixed number of INCHES, not a fraction: the grid's height
    # changes with --cols and --per-bucket, and a fractional top margin would let
    # the two-line suptitle land on the block titles at some shapes and not
    # others. Two rows of text at 10pt plus the block captions is ~1.15 in.
    head_in, grid_in = 1.15, nrow * cell
    fig = plt.figure(figsize=(2 * ncol * cell + args.gap, grid_in + head_in))
    outer = fig.add_gridspec(1, 2, wspace=args.gap / (2 * ncol * cell), left=0.004,
                             right=0.996, bottom=0.01,
                             top=grid_in / (grid_in + head_in))

    for b, frac in enumerate(args.fractions):
        gs = outer[0, b].subgridspec(nrow, ncol, wspace=0.03, hspace=0.03)
        rr = rows[frac]
        for j in range(nrow * ncol):
            ax = fig.add_subplot(gs[j // ncol, j % ncol])
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= len(rr):
                ax.set_facecolor("white")
                continue
            r = int(rr[j])
            img = Image.open(os.path.join(args.out, index.at[r, "image"]))
            if args.thumb:
                img = img.resize((args.thumb, args.thumb), Image.BICUBIC)
            ax.imshow(np.asarray(img))
        # The block title carries the bucket's own CVaR so the picture and the
        # number in the table are attached to each other on the page.
        sub = np.asarray(scores)[rr]
        title = (rf"top {100*frac:g}% of the $A_{{knn}}$ ranking"
                 if frac < 0.5 else rf"top {100*frac:g}% (control)")
        ax0 = fig.add_subplot(outer[0, b], frameon=False)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(f"{title}\nmean $A_{{knn}}$ of these 50 = {sub.mean():.4f}",
                      fontsize=9, pad=6)
        ax0.patch.set_alpha(0)

    spec = get_spec(model)
    head = f"{spec.label}  --  {spec.arch}, {spec.source}"
    if stats:
        head += ("   |   FD$_{%s}$ = %.2f,  CVaR$_{0.01}$ = %.3f,  mean = %.3f"
                 % (args.backbone, stats["fd"], stats["cvar01"], stats["mean"]))
    fig.suptitle(head + f"\nranked in {args.backbone} space; {args.per_bucket} drawn "
                        f"uniformly from each bucket, seed {args.draw_seed}",
                 fontsize=10, y=0.995, va="top")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[panel] {model} -> {path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", default=CELEBA_MODELS)
    p.add_argument("--backbone", default=BACKBONE,
                   help="The space the ranking is taken in. DINOv2 by default; the "
                        "ranking IS a property of the space, so changing this asks a "
                        "different question rather than redrawing the same one.")
    p.add_argument("--fractions", type=float, nargs="+", default=DEFAULT_FRACTIONS,
                   help="Buckets, as fractions of the ranking measured FROM THE MOST "
                        "ANOMALOUS END. Two of them, shown side by side.")
    p.add_argument("--per-bucket", type=int, default=50)
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--cell", type=float, default=0.82, help="Inches per image.")
    p.add_argument("--gap", type=float, default=0.55, help="Inches between blocks.")
    p.add_argument("--thumb", type=int, default=192,
                   help="Downsample each PNG before drawing. 0 keeps 256px; the "
                        "default keeps a 100-image figure under ~15 MB.")
    p.add_argument("--draw-seed", type=int, default=0,
                   help="Seeds the uniform draw within each bucket. Recorded in the "
                        "figure and in panel_index.csv: the selection has to be "
                        "reproducible or the panel is a curation.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--out", default=os.path.join(REPO, "output", "06_celeba_zoo"))
    p.add_argument("--fig-out", default=None, help="Default: alongside --out.")
    args = p.parse_args()

    args.fig_out = args.fig_out or args.out
    os.makedirs(args.fig_out, exist_ok=True)
    metrics = None
    mpath = os.path.join(args.out, "metrics.csv")
    if os.path.exists(mpath):
        metrics = pd.read_csv(mpath, float_precision="round_trip")
        metrics = metrics[metrics["backbone"] == args.backbone].set_index("model")

    records = []
    for model in args.models:
        spath = os.path.join(args.out, "scores", f"{model}_{args.backbone}.npy")
        ipath = os.path.join(args.out, f"index_{model}.csv")
        if not os.path.exists(spath):
            raise SystemExit(f"[panel] no scores at {spath}. Run score_zoo.py first -- "
                             f"the panel must rank the SAME vector the table reports, "
                             f"not a freshly computed one.")
        if not os.path.exists(ipath):
            raise SystemExit(f"[panel] no index at {ipath}. Run generate_zoo.py")
        scores = np.load(spath)
        index = pd.read_csv(ipath).set_index("row")
        if len(scores) != len(index):
            raise SystemExit(f"[panel] {model}: {len(scores)} scores against "
                             f"{len(index)} indexed images -- the two are not the "
                             f"same run")

        # One rng per model, re-seeded, so a model's draw does not depend on how
        # many models were plotted before it.
        rng = np.random.default_rng(args.draw_seed)
        rank_of = np.empty(len(scores), dtype=np.int64)
        rank_of[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
        rows = {f: draw_rows(scores, f, args.per_bucket, rng, model)
                for f in args.fractions}
        # Two blocks drawn from overlapping buckets is not a bug -- the top 50%
        # contains the top 1% -- but a sample that lands on the SAME rows makes
        # the two blocks identical and the figure says nothing. Loud, not fatal.
        if len(args.fractions) == 2:
            a, b = (set(map(int, rows[f])) for f in args.fractions)
            if a == b:
                print(f"[panel] WARNING {model}: both blocks drew the same rows -- "
                      f"the figure compares nothing. n={len(scores)} is too small "
                      f"for these --fractions.", flush=True)

        stats = None
        if metrics is not None and model in metrics.index:
            r = metrics.loc[model]
            stats = {"fd": float(r["fd"]), "mean": float(r["knn_mean"]),
                     "cvar01": float(r["knn_cvar_t0.01"])}
        panel(model, rows, scores, index, args,
              os.path.join(args.fig_out, f"zoo_panel_{model}.png"), stats)

        for f, rr in rows.items():
            for r in rr:
                records.append({"model": model, "backbone": args.backbone,
                                "bucket": f, "rank": int(rank_of[r]), "row": int(r),
                                "seed": int(index.at[int(r), "seed"]),
                                "knn_score": float(scores[r]),
                                "image": index.at[int(r), "image"]})
    pd.DataFrame(records).to_csv(os.path.join(args.out, "panel_index.csv"), index=False)
    print(f"[panel] {len(records)} rows -> {os.path.join(args.out, 'panel_index.csv')}",
          flush=True)


if __name__ == "__main__":
    main()
