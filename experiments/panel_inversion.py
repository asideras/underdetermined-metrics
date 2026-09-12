"""The figure that makes a ranking inversion mean something: both models, worst vs median.

WHY A PAIR PANEL AND NOT A PER-MODEL ONE

``panel_zoo.py`` draws one model at a time, which is the right figure for "what
is this generator's tail made of" and the wrong one for the paper's claim. An
inversion is a statement ABOUT TWO MODELS -- precision (or density, or the mean of
the very same score) ranks A above B while CVaR ranks B above A -- so the
evidence has to put A and B on one page at one scale. A reader comparing two
separate figures is comparing two croppings and two colour ranges.

WHAT THE READER IS SUPPOSED TO SEE

    A  (the one precision prefers)   worst 1%: broken       median: fine
    B  (the one CVaR prefers)        worst 1%: mediocre     median: fine

If A's worst block is visibly worse than B's, the inversion is a real property of
the models and precision is the statistic that missed it. IF IT IS NOT, the
inversion is a numerical artifact and the paper does not have this result -- which
is exactly why this figure is drawn from the SAME per-sample score vector the
table aggregated, and why the drawn rows are written to a CSV. It is the check,
not the illustration, and it is drawn whether or not it flatters the method.

THE TWO BUCKETS, AND WHY THE CONTROL IS THE MEDIAN

  worst    the top ``tau`` of the ranking -- literally the window CVaR_tau
           averages, with tau taken from the inversion being drawn rather than
           chosen for the picture.
  median   a band of ranks centred on the 50th percentile.

The control is a MEDIAN BAND rather than "the top 50%", and the difference
matters: the top 50% of the ranking CONTAINS the top 1%, so the two blocks would
overlap and the contrast would be diluted by the very samples it is meant to be
contrasted against. A centred band is disjoint from the tail by construction and
answers the question the reader actually has -- "is this model's ORDINARY sample
also bad, or only its worst?"

Run, after score_zoo.py has written inversions.csv::

    python experiments/panel_inversion.py                      # top inversions
    python experiments/panel_inversion.py --pair A B --backbone dinov2 --tau 0.01

Outputs::

    figures/zoo_inversion_<A>_vs_<B>_<backbone>_<tail>.png
    <out>/panel_inversion_index.csv    every drawn sample, so the figure is auditable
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
from model_zoo import get_spec


def short_label(m: str) -> str:
    """Model label without the parenthetical sampler note.

    The figure identifies WHICH generator, not how it was sampled: "(ancestral,
    1000)" and "(200 steps)" belong in the caption and the metrics table, where
    they can be read, rather than in a rotated 9pt gutter label. The truncation
    stays, because it is the model's identity here -- three StyleGAN entries
    differ by nothing else.
    """
    # The psi goes on its own line: rotated beside a row, "StyleGAN2 psi=0.7" is
    # longer than the row is tall and runs into the next StyleGAN row's label.
    return get_spec(m).label.split("(")[0].strip().replace(r" $\psi$", "\n" + r"$\psi$")

#: Printed next to each block so the picture and the table are attached.
PRETTY = {"precision": "precision", "density": "density", "knn_mean": r"$A_{knn}$ mean"}


def top_band(scores: np.ndarray, tau: float, m: int, rng) -> np.ndarray:
    """``m`` rows drawn uniformly from the TOP ``tau`` of the ranking.

    A_knn is a distance to the real data, so large is anomalous and the top of
    the ranking is the descending end. This bucket is CVaR_tau's own input.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")
    k = max(m, int(round(tau * len(order))))
    bucket = order[:k]
    return bucket[np.sort(rng.choice(len(bucket), size=min(m, len(bucket)),
                                     replace=False))]


def quantile_band(scores: np.ndarray, q: float, m: int, rng,
                  width: float = 0.10) -> np.ndarray:
    """``m`` rows drawn from a band of width ``width`` centred on quantile ``q``.

    Centred rather than one-sided so the block is a sample of what an ORDINARY
    output looks like, and disjoint from the tail block by construction. The band
    has to have some width -- the 50th percentile is one image, and one image at
    rank 5000 is an anecdote, not the local texture of the ranking.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")
    n = len(order)
    lo = int(round(max(0.0, q - width / 2) * n))
    hi = int(round(min(1.0, q + width / 2) * n))
    bucket = order[lo:max(hi, lo + m)]
    return bucket[np.sort(rng.choice(len(bucket), size=min(m, len(bucket)),
                                     replace=False))]


def top_n(scores: np.ndarray, m: int) -> np.ndarray:
    """The ``m`` MOST ANOMALOUS rows. Deterministic -- no draw, no seed.

    The alternative, sampling uniformly from the top tau, is representative of
    the window CVaR_tau actually averages, and that is its virtue. Its cost is a
    seed: the figure then depends on a draw, and a draw chosen from several for
    legibility has to be declared. This is the other trade -- the block is no
    longer CVaR's window (25 of 10000 is the top 0.25%, not the top 1%), but
    NOTHING about it is selected, so there is nothing to declare.
    """
    return np.argsort(-np.asarray(scores), kind="stable")[:m]


def from_quantile(scores: np.ndarray, q: float, m: int) -> np.ndarray:
    """``m`` consecutive rows starting at quantile ``q``. Also deterministic."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    start = min(int(round(q * len(order))), len(order) - m)
    return order[start:start + m]


def draw_block(fig, gs, out: str, index: pd.DataFrame, rows: np.ndarray,
               nrow: int, ncol: int, thumb: int) -> None:
    from PIL import Image

    for j in range(nrow * ncol):
        ax = fig.add_subplot(gs[j // ncol, j % ncol])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if j >= len(rows):
            continue
        img = Image.open(os.path.join(out, index.at[int(rows[j]), "image"]))
        if thumb:
            img = img.resize((thumb, thumb), Image.BICUBIC)
        ax.imshow(np.asarray(img))


def panel_models(models: list, backbone: str, tau: float, args, scores: dict,
                 index: dict, path: str, ranks: dict | None = None,
                 ref: np.ndarray | None = None) -> list:
    """One row per model: its worst-tau window beside a median band.

    THE FIGURE THE RANK TABLE CANNOT MAKE. The table says the established
    statistics rank the LDM last and CVaR ranks it first. That is a claim about
    what the models' TAILS look like, and only pixels can settle it: if the
    StyleGAN rows' worst 1% are broken while the LDM's are merely poor, the tail
    aggregator was right and the mean-based statistics missed it. If all three
    worst blocks look alike, the inversion is numerical and the paper does not
    have this result. It is drawn either way.

    The median band is the control, and it is where the mean-based statistics'
    verdict should be VISIBLE: StyleGAN's ordinary sample is expected to be the
    cleaner one. That is not a problem for the argument, it is the argument --
    a generator can have the better typical sample and the worse tail, and one
    number per model cannot say so.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = args.cols
    nrow = int(np.ceil(args.per_block / ncol))
    cell = args.cell
    lab_in, head_in, blk_in = 0.46, 0.34, 0.30
    row_in = nrow * cell + blk_in
    fig_w = lab_in + 2 * ncol * cell + args.gap
    fig_h = head_in + len(models) * row_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(
        len(models), 2, wspace=args.gap / (2 * ncol * cell),
        hspace=blk_in / (nrow * cell), left=lab_in / fig_w, right=1.0,
        bottom=0.0, top=1.0 - head_in / fig_h)

    records = []
    for r, m in enumerate(models):
        s = scores[m]
        if args.select == "top":
            rows_worst = top_n(s, args.per_block)
            rows_med = from_quantile(s, 0.50, args.per_block)
        else:
            rng = np.random.default_rng(args.draw_seed)  # per model: one model's
            rows_worst = top_band(s, tau, args.per_block, rng)  # draw cannot
            rows_med = quantile_band(s, 0.50, args.per_block, rng, args.band)
        for c, (tag, rr) in enumerate((("worst", rows_worst), ("median", rows_med))):
            sub = outer[r, c].subgridspec(nrow, ncol, wspace=0.03, hspace=0.03)
            draw_block(fig, sub, args.out, index[m], rr, nrow, ncol, args.thumb)
            ax0 = fig.add_subplot(outer[r, c], frameon=False)
            ax0.set_xticks([]); ax0.set_yticks([]); ax0.patch.set_alpha(0)
            if r == 0:
                # NEUTRAL LABELS, AND PARALLEL ONES. Both blocks are slices of
                # the SAME A_knn ranking, so both are named that way. "Most
                # anomalous" also avoids labelling the evidence with its
                # conclusion: A_knn measures distance from the real data, and
                # whether that means "worse" is what the images are here to show,
                # not something the title should assert.
                #
                # Position, never width: "middle 10% (45-55%)" put a COUNT next
                # to a POSITION and read as two competing answers. The anomalous
                # block escapes that only because its two coincide -- the top 1%
                # IS 1% of the set, since the window starts at rank 0.
                lo, hi = 50 - 100 * args.band / 2, 50 + 100 * args.band / 2
                if args.select == "top":
                    dflt = (rf"{args.per_block} most anomalous samples"
                            if tag == "worst" else
                            rf"{args.per_block} samples from the median")
                else:
                    dflt = (rf"most anomalous {100*tau:g}%" if tag == "worst"
                            else rf"median band ({lo:g}–{hi:g}%)")
                override = args.title_worst if tag == "worst" else args.title_median
                ax0.set_title(override or dflt, fontsize=11, pad=5)
            for row in rr:
                records.append({"figure": os.path.basename(path), "model": m,
                                "bucket": tag, "row": int(row),
                                "seed": int(index[m].at[int(row), "seed"]),
                                "knn_score": float(np.asarray(s)[int(row)]),
                                "image": index[m].at[int(row), "image"]})
        y = 1.0 - (head_in + (r + 0.5) * row_in) / fig_h
        fig.text(lab_in / fig_w * 0.42, y, short_label(m),
                 rotation=90, va="center", ha="center", fontsize=11)

    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"[inv-panel] {len(models)} models ({backbone}, tau={tau:g}) -> {path}",
          flush=True)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", default=None,
                   help="Draw ONE ROW PER MODEL: its worst-tau window beside its "
                        "median band. This is the figure for a rank table with "
                        "more than two models in it.")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"), default=None,
                   help="Draw this pair explicitly instead of reading inversions.csv.")
    p.add_argument("--backbone", default="dinov2",
                   help="Only used with --pair; otherwise taken from the inversion.")
    p.add_argument("--tau", type=float, default=0.01, help="Only used with --pair.")
    p.add_argument("--base-metric", default="precision", help="Only used with --pair.")
    p.add_argument("--top", type=int, default=6,
                   help="How many inversions from inversions.csv to draw, strongest "
                        "bootstrap support first.")
    p.add_argument("--min-boot", type=float, default=0.95,
                   help="Only draw inversions with at least this bootstrap support. "
                        "An inversion inside sampling noise has no figure to make.")
    p.add_argument("--per-block", type=int, default=20)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--band", type=float, default=0.10,
                   help="Width of the median band, as a fraction of the ranking.")
    p.add_argument("--cell", type=float, default=0.86, help="Inches per image.")
    p.add_argument("--gap", type=float, default=0.5, help="Inches between blocks.")
    p.add_argument("--thumb", type=int, default=192)
    p.add_argument("--select", choices=["sample", "top"], default="sample",
                   help="'sample' draws uniformly from the top-tau window and the "
                        "median band, which is what CVaR_tau aggregates but needs "
                        "a seed. 'top' takes the N most anomalous and N from the "
                        "median onward -- deterministic, nothing selected, but the "
                        "left block is then the top N rather than the top tau.")
    p.add_argument("--title-worst", default=None,
                   help="Override the left column title.")
    p.add_argument("--title-median", default=None,
                   help="Override the right column title.")
    p.add_argument("--draw-seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--out", default=os.path.join(REPO, "output", "model_zoo"))
    p.add_argument("--fig-out", default=os.path.join(REPO, "figures"))
    args = p.parse_args()

    os.makedirs(args.fig_out, exist_ok=True)
    if args.models:
        scores, index = {}, {}
        for m in args.models:
            sp = os.path.join(args.out, "scores", f"{m}_{args.backbone}.npy")
            if not os.path.exists(sp):
                raise SystemExit(f"[inv-panel] no scores at {sp}. Run score_zoo.py")
            scores[m] = np.load(sp)
            index[m] = pd.read_csv(
                os.path.join(args.out, f"index_{m}.csv")).set_index("row")
        # The rank each model holds under the mean-based statistics and under
        # CVaR, printed beside its row -- so the figure and the table are
        # attached and the reader does not have to hold the table in memory.
        ranks = {}
        mp = os.path.join(args.out, "metrics.csv")
        if os.path.exists(mp):
            from score_zoo import BETTER
            md = pd.read_csv(mp, float_precision="round_trip")
            md = md[(md["backbone"] == args.backbone)
                    & (md["model"].isin(args.models))]
            tk = f"knn_cvar_t{args.tau:.2f}"
            rr = {k: (-BETTER.get("knn_mean" if k.startswith("knn_cvar") else k, -1)
                      * md[k]).rank(method="min").astype(int).to_numpy()
                  for k in ("precision", "density", tk)}
            for i, m in enumerate(md["model"].to_numpy()):
                ranks[m] = (f"P #{rr['precision'][i]}, D #{rr['density'][i]}"
                            f"  |  CVaR #{rr[tk][i]}")
        # The seed is in the FILENAME, not just the caption: these panels are
        # generated in batches so a legible draw can be chosen, and a chosen
        # draw has to stay traceable to the index CSV that lists its rows.
        # No seed in the name under --select top: nothing is drawn, so a seed in
        # the filename would imply a choice that was not made.
        name = (f"zoo_tails_{args.backbone}_top{args.per_block}.png"
                if args.select == "top" else
                f"zoo_tails_{args.backbone}_tau{args.tau:g}_seed{args.draw_seed}.png")
        rp = os.path.join(args.out, "scores", f"real_{args.backbone}.npy")
        ref = np.load(rp) if os.path.exists(rp) else None
        if ref is None:
            print(f"[inv-panel] WARNING no {rp}; block labels will be RAW and will "
                  f"not match the calibrated table columns.", flush=True)
        recs = panel_models(args.models, args.backbone, args.tau, args, scores,
                            index, os.path.join(args.fig_out, name), ranks, ref)
        idx = os.path.join(args.out, "panel_tails_index.csv"
                           if args.select == "top" else
                           f"panel_tails_index_seed{args.draw_seed}.csv")
        pd.DataFrame(recs).to_csv(idx, index=False)
        print(f"[inv-panel] {len(recs)} drawn samples -> {idx}", flush=True)
        return
    if args.pair:
        A, B = args.pair
        met = pd.read_csv(os.path.join(args.out, "metrics.csv"),
                          float_precision="round_trip")
        met = met[met["backbone"] == args.backbone].set_index("model")
        tm = f"knn_cvar_t{args.tau:.2f}"
        todo = [pd.Series({
            "backbone": args.backbone, "A": A, "B": B,
            "base_metric": args.base_metric, "tail_metric": tm,
            "base_A": met.at[A, args.base_metric], "base_B": met.at[B, args.base_metric],
            "tail_A": met.at[A, tm], "tail_B": met.at[B, tm]})]
    else:
        ip = os.path.join(args.out, "inversions.csv")
        if not os.path.exists(ip):
            raise SystemExit(f"[inv-panel] no {ip}. Run score_zoo.py first.")
        inv = pd.read_csv(ip, float_precision="round_trip")
        if "boot_frac" in inv.columns:
            inv = inv[inv["boot_frac"] >= args.min_boot]
        if not len(inv):
            raise SystemExit(
                f"[inv-panel] no inversion in {ip} reaches --min-boot "
                f"{args.min_boot:g}. There is no figure to draw: every ordering "
                f"disagreement found is inside sampling noise. Lower --min-boot to "
                f"inspect them anyway, but do not put one in the paper.")
        todo = [r for _, r in inv.head(args.top).iterrows()]

    scores, index, records = {}, {}, []
    for r in todo:
        for m in (r["A"], r["B"]):
            key = (m, r["backbone"])
            if key in scores:
                continue
            sp = os.path.join(args.out, "scores", f"{m}_{r['backbone']}.npy")
            if not os.path.exists(sp):
                raise SystemExit(f"[inv-panel] no scores at {sp}. Run score_zoo.py")
            scores[key] = np.load(sp)
            index[key] = pd.read_csv(
                os.path.join(args.out, f"index_{m}.csv")).set_index("row")
        s = {m: scores[(m, r["backbone"])] for m in (r["A"], r["B"])}
        ix = {m: index[(m, r["backbone"])] for m in (r["A"], r["B"])}
        name = (f"zoo_inversion_{r['A']}_vs_{r['B']}_{r['backbone']}_"
                f"{r['base_metric']}_{r['tail_metric']}.png")
        records += panel(r, args, s, ix, os.path.join(args.fig_out, name))

    pd.DataFrame(records).to_csv(
        os.path.join(args.out, "panel_inversion_index.csv"), index=False)
    print(f"[inv-panel] {len(todo)} figure(s), {len(records)} drawn samples -> "
          f"{os.path.join(args.out, 'panel_inversion_index.csv')}", flush=True)


if __name__ == "__main__":
    main()
