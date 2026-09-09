"""The same generator, the same defect, made RARE: a mixture over two truncations.

WHY THIS EXISTS

``truncation_sweep.py`` shows FID is non-monotone in psi and therefore takes the
same value on two visibly different sample sets. That is a real result and a
known one -- it is the motivation Kynkaanniemi et al. gave for improved
precision/recall in 2019 -- and precision/recall duly separates the two
branches, as do density, coverage, and the plain MEAN of A_knn.

That is not a failure of the theory, it is a PREDICTION of it. Under the
decomposition M = E[A(x)] + C, precision and density have C = 0 and are pure
expected anomaly scores. A defect carried by EVERY sample moves the expectation,
so a mean-based statistic reads it. Nothing is diluted because nothing is rare.

The claim is about the other regime. A defect present at rate alpha contributes
at most alpha to any BOUNDED per-sample mean -- precision cannot fall by more
than alpha, and at alpha = 0.01 that is 0.01, inside run-to-run noise. The
(alpha, delta) grid already shows this with a contaminant the pipeline
constructed. This shows it with a contaminant THE GENERATOR ITSELF PRODUCED:

    Pg(alpha) = (1 - alpha) . samples(psi_clean)  +  alpha . samples(psi_bad)

                        contaminant content            contaminant rate
    (alpha, delta) grid   constructed                    constructed
    truncation_mixture    THE GENERATOR'S OWN SAMPLES    constructed
    truncation_sweep      the generator's own samples    n/a, nothing is rare

Exactly one of the two constructed surfaces is removed, and it is the one
reviewers attack: "you blurred images and showed a blur detector finds blur"
does not survive contact with "you sampled one released checkpoint at two
truncation levels and mixed them".

ALPHA MUST STAY CONTROLLED. The claim under test is *the metric fails to report a
defect present at rate alpha*, which is not stateable without knowing alpha. The
uncontrolled alternative -- take psi = 1.0 as shipped and show FID misses its
naturally malformed tail -- needs per-sample labels for which samples are
malformed, and the identifiability argument says that if those labels existed in
feature space the metric would not be needed. Drawing the bad half from psi_bad
supplies exactly those labels for free, WITHOUT the experimenter choosing what a
bad sample looks like -- which is also what makes ``labels_alpha*.npy``, and the
AUROC and tail-purity columns built on it, honest.

THE SEED PARTITION IS NESTED. Fix S = [seed0, seed0 + n). For each alpha the LAST
ceil(alpha*n) seeds are drawn at psi_bad and the rest at psi_clean. The swapped
block only grows, so two adjacent cells differ by the newly swapped samples and
by nothing else, and no seed is ever used twice within a cell. n is constant
across alpha: FD is biased by sample size and a varying n would confound the bias
with the effect.

WHERE THIS BREAKS THE SWEEP'S DISCIPLINE, DELIBERATELY. ``truncation_sweep.py``
caches nothing -- correct there, because each psi is scored once. Here the two
endpoint feature matrices are reused by EVERY alpha cell and mixing is an index
operation on rows: embedding is per-sample and stateless, so the features of a
mixed set equal the mixed rows of the two matrices. Two generation passes, not
|alpha| passes. They are cached under $TAILGEN_CACHE keyed by
(pkl, psi, seed0, n, backbone).

THE CONSISTENCY CHECK THIS BUYS. The alpha = 0 cell IS the psi_clean sample set
and alpha = 1 IS the psi_bad one, so every column -- FID, P, R, D, C, mean, every
tau -- must reproduce the corresponding row of the psi sweep's CSV. That is a
hard assertion here, not a note (CHECK A). It is only meaningful because the
features are REGENERATED rather than read out of the sweep's own arrays; reusing
those would make the check vacuously true.

PRE-REGISTERED PREDICTIONS, reported whether or not they hold (:func:`predictions`):

  1. FID flat in alpha for alpha <= 0.01, against the psi sweep's FID range.
  2. Precision falls by AT MOST alpha. An inequality, not a prediction. Density
     likewise; recall and coverage are real-side and should be flatter still.
  3. A_knn mean flat; CVaR_tau moves, most strongly for tau near alpha, and
     washes out at tau = 1 which IS the mean.
  4. The tau at which CVaR departs from its alpha = 0 value tracks alpha.

THE PRE-REGISTERED FAILURE. Inception may not separate psi_bad smears from
CelebA-HQ's own outliers well enough for CVaR to move at alpha = 0.01 -- the psi
sweep already warns of it, since at psi = 1.0 its panel holds destroyed samples
while the calibrated tail is still 0.984. If that happens it is REPORTED, not
tuned around, and it becomes the entry point for the domain-trained extractor:
rerun the identical alpha cells through the autoencoder backbone and show the
crossing move to a smaller alpha.

Run::

    ./scripts/truncation_mixture.sh
    python experiments/truncation_mixture.py --alphas 0 0.01 1.0 --n 512   # smoke

Outputs, under ``--out``::

    mixture.csv              one row per alpha
    scores_alpha<a>.npy      the n per-sample A_knn scores of that cell
    labels_alpha<a>.npy      which of those rows came from psi_bad
    ../../figures/truncation_global_vs_rare.png
    ../../figures/mixture_panel.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from tailgen.metrics.frechet import ReferenceStats
from tailgen.metrics.prdc import compute_prdc, knn_radii

from aggregation_2x2 import DEFAULT_TAUS, aggregate_both, knn_score, tkey
# Everything about the generator, the pools and the panel is IMPORTED from the
# psi sweep, never reimplemented. The two experiments are meant to be read on one
# figure, and "identical to the sweep" has to be enforceable by reading the
# import list rather than by diffing two copies of a function.
import truncation_sweep as TS
from truncation_sweep import (PKL, SG3, feature_view, fanout, figure_panel,
                              quantile_rows, real_images, reference_tail, replay,
                              set_determinism, sha)

#: THE GRID'S OWN ALPHA AXIS, value for value: sweep_grid.py's DEFAULT_ALPHAS.
#: Not a new axis. These two experiments are meant to be read against the
#: (alpha, delta) grid, and an alpha axis chosen here would make every comparison
#: an apples-to-oranges one for no gain. It also fixes a real defect in the first
#: version of this file: alpha = 0.002 is NINETEEN samples out of 9500, which is
#: below any rate worth naming and inside the sampling noise of every metric in
#: the table. 0.10 is the ceiling, as it is there.
#:
#: 1.0 is NOT part of the axis -- it is the endpoint that must reproduce the psi
#: sweep's psi_bad row, which is what makes CHECK A two-sided. It is excluded
#: from every figure.
DEFAULT_ALPHAS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 1.0]


def akey(a: float) -> str:
    return f"{a:g}"


def auroc(scores: np.ndarray, bad: np.ndarray) -> float:
    """AUROC of the per-sample score for bad-vs-clean WITHIN one cell.

    Available only because the contaminant is drawn from psi_bad: the labels are
    a by-product of the design rather than an annotation someone made. Ties get
    average ranks, so a scorer that cannot separate at all reads exactly 0.5.
    """
    from scipy.stats import rankdata

    n1 = int(bad.sum())
    n0 = len(bad) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tail_purity(scores: np.ndarray, bad: np.ndarray, tau: float) -> float:
    """Fraction of the top tau of the ranking that is actually a psi_bad sample.

    The direct measurement of what a tail aggregator is aggregating. CVaR_tau
    moving is evidence; CVaR_tau moving BECAUSE its window filled with the
    injected samples is the mechanism, and only the labels can tell them apart.
    """
    n = len(scores)
    m = max(1, int(round(tau * n)))
    idx = np.argpartition(scores, n - m)[n - m:]
    return float(bad[idx].mean())


# ---------------------------------------------------------------------------
# Features: two generation passes, cached.
# ---------------------------------------------------------------------------
def cache_paths(args) -> dict:
    """One file per pool, keyed by everything that changes its contents."""
    stem = os.path.splitext(os.path.basename(args.pkl))[0]
    out = {"ref": os.path.join(
        args.cache_dir,
        f"trunc_ref_{args.backbone}_n{args.n}_seed{args.ref_seed}_{args.split}.npz")}
    for psi in (args.psi_clean, args.psi_bad):
        out[f"{psi:g}"] = os.path.join(
            args.cache_dir,
            f"trunc_{stem}_{args.backbone}_psi{psi:g}_n{args.n}_seed{args.seed0}.npz")
    return out


def get_features(args, seeds: np.ndarray) -> dict:
    """Load what is cached, generate and cache the rest.

    REGENERATED, not lifted out of truncation_sweep.py's saved features. CHECK A
    asserts that these reproduce that run's numbers, and an assertion comparing
    an array with itself is not an assertion.
    """
    paths = cache_paths(args)
    feats, todo = {}, []
    for key, path in paths.items():
        if os.path.exists(path) and not args.force:
            with np.load(path) as z:
                if z["seeds_sha"].item() != sha(seeds) and key != "ref":
                    raise SystemExit(
                        f"[mix] {path} was built from a different seed list "
                        f"({z['seeds_sha'].item()} vs {sha(seeds)}). Rerun with --force.")
                feats[key] = z["f"]
            print(f"[mix] cached {key}: {feats[key].shape} <- {os.path.basename(path)}",
                  flush=True)
        else:
            todo.append(key)
    if todo:
        res = fanout(todo, seeds, args)
        os.makedirs(args.cache_dir, exist_ok=True)
        for key in todo:
            feats[key] = res[key]["feats"]
            np.savez(paths[key], f=feats[key], seeds_sha=np.array(sha(seeds)),
                     seeds=seeds)
            print(f"[mix] cached {key} -> {paths[key]}", flush=True)
    return feats


# ---------------------------------------------------------------------------
# CHECK A: the two endpoints ARE the psi sweep's rows.
# ---------------------------------------------------------------------------
def check_endpoints(df: pd.DataFrame, args) -> None:
    src = os.path.join(args.sweep_in, "truncation.csv")
    if not os.path.exists(src):
        raise SystemExit(
            f"[mix] no psi sweep at {src}. The endpoints of this experiment are two of "
            f"its rows and the two are meant to be read on one figure, so it is a "
            f"prerequisite, not an optional cross-check. Run scripts/truncation_sweep.sh")
    g = pd.read_csv(src, float_precision="round_trip")
    # n first, because it is the one mismatch that makes every column disagree at
    # once and would otherwise be reported as a bewildering FID error. FD is
    # biased by sample size, so a sweep at a different n is not a comparable
    # experiment however well the rest of the knobs line up.
    n_sweep = sorted(set(int(v) for v in g["n"]))
    if n_sweep != [args.n]:
        raise SystemExit(
            f"[mix] CHECK A: the psi sweep in {src} was run at n={n_sweep}, this run at "
            f"n={args.n}. FD is biased by sample size, so the endpoints cannot "
            f"reproduce its rows and the two experiments are not comparable. Match --n, "
            f"or point --sweep-in at a sweep run at this n.")
    pairs = [(0.0, args.psi_clean), (1.0, args.psi_bad)]
    checked = 0
    for a, psi in pairs:
        cell = df[np.isclose(df["alpha"], a)]
        row = g[np.isclose(g["psi"], psi)]
        if not len(cell) or not len(row):
            print(f"[mix] CHECK A: no cell at alpha={a:g} or no sweep row at "
                  f"psi={psi:g} -- skipped", flush=True)
            continue
        cols = [c for c in cell.columns if c in row.columns
                and c not in ("psi", "alpha") and cell[c].dtype.kind == "f"]
        worst, worst_c = 0.0, None
        for c in cols:
            u, v = float(cell[c].iloc[0]), float(row[c].iloc[0])
            if not np.isfinite(u) or not np.isfinite(v):
                continue
            rel = abs(u - v) / max(abs(v), 1e-12)
            if rel > worst:
                worst, worst_c = rel, c
        if worst > args.endpoint_tol:
            u = float(cell[worst_c].iloc[0]); v = float(row[worst_c].iloc[0])
            raise SystemExit(
                f"[mix] CHECK A FAILED: alpha={a:g} should BE psi={psi:g}, but "
                f"{worst_c} is {u:.8g} here against {v:.8g} in {src} "
                f"(relative {worst:.2e} > --endpoint-tol {args.endpoint_tol:g}). The two "
                f"experiments are not comparable and the paired figure must not be "
                f"drawn. Check --ref-seed/--seed0/--n/--score-k/--prdc-k/--taus/--pkl.")
        print(f"[mix] CHECK A: alpha={a:g} reproduces psi={psi:g} across {len(cols)} "
              f"columns (worst relative deviation {worst:.2e} on {worst_c})", flush=True)
        checked += 1
    if checked < 2:
        raise SystemExit("[mix] CHECK A needs BOTH endpoints; refusing to continue.")


def predictions(df: pd.DataFrame, g: pd.DataFrame, args) -> pd.DataFrame:
    """Score the pre-registered predictions. Reported whether or not they hold."""
    rare = df[df["alpha"] < 1.0].copy()
    base = rare[np.isclose(rare["alpha"], 0.0)].iloc[0]
    frange = float(g["fid"].max() - g["fid"].min()) or 1.0
    tail = f"knn_tail_{tkey(args.tau)}"
    out = []
    for _, r in rare.iterrows():
        a = float(r["alpha"])
        if a == 0:
            continue
        out.append({
            "alpha": a,
            "d_fid": abs(r["fid"] - base["fid"]),
            "d_fid_pct_of_psi_range": 100 * abs(r["fid"] - base["fid"]) / frange,
            "d_precision": base["precision"] - r["precision"],
            "precision_bound_alpha": a,          # P2: the drop cannot exceed alpha
            "P2_holds": bool(base["precision"] - r["precision"] <= a + 1e-9),
            "d_density": abs(r["density"] - base["density"]),
            "d_recall": abs(r["recall"] - base["recall"]),
            "d_coverage": abs(r["coverage"] - base["coverage"]),
            "d_knn_mean": abs(r["knn_mean"] - base["knn_mean"]),
            "d_knn_tail": abs(r[tail] - base[tail]),
            "tail_over_mean": (abs(r[tail] - base[tail]) /
                               max(abs(r["knn_mean"] - base["knn_mean"]), 1e-12)),
            "auroc": r.get("auroc", float("nan")),
            "tail_purity_at_tau": r.get(f"tail_purity_{tkey(args.tau)}", float("nan")),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# The paired figure.
# ---------------------------------------------------------------------------
#: One colour per metric, shared by both panels. The panels differ in the x axis
#: and in nothing else, so a metric that changed colour between them would be
#: inviting the reader to attribute the difference to the palette.
STYLE = {
    "fid":       ("FID",              "#111111", "o", "-"),
    "precision": ("precision",        "#1b7837", "o", "-"),
    "recall":    ("recall",           "#762a83", "s", "-"),
    "density":   ("density",          "#4393c3", "^", "-"),
    "coverage":  ("coverage",         "#e08214", "v", "-"),
    "knn_mean":  (r"$A_{knn}$ mean",  "#7f7f7f", "^", "--"),
    "TAIL":      (r"$A_{knn}$ CVaR",  "#d62728", "s", "-"),
}


def figure_paired(g: pd.DataFrame, df: pd.DataFrame, args, path: str) -> None:
    """Global on the left, rare on the right, normalised to the SAME baseline.

    Every curve is divided by its value at psi = psi_clean, which is also the
    alpha = 0 cell -- the two panels share one baseline, so both start at 1.0 at
    their left edge and the eye compares MOVEMENT rather than level. Levels are
    not comparable across metrics and normalising is the only way to put FID,
    a probability and a ratio on one axis honestly.

    Raw FID rides a twin axis on the left panel, because its non-monotonicity in
    its own units is the left panel's result and a ratio hides how large the
    swing is.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tail = f"knn_tail_{tkey(args.tau)}"
    keys = ["fid", "precision", "recall", "density", "coverage", "knn_mean", tail]
    g = g[g["psi"] >= args.psi_clean - 1e-9].sort_values("psi")
    rare = df[df["alpha"] < 1.0].sort_values("alpha")
    base = {k: float(g[np.isclose(g["psi"], args.psi_clean)][k].iloc[0]) for k in keys}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 4.2), sharey=True)
    for ax, frame, xcol in ((axL, g, "psi"), (axR, rare, "alpha")):
        for k in keys:
            lbl, col, mk, ls = STYLE["TAIL" if k == tail else k]
            if k == tail:
                lbl = lbl + rf"$_{{{args.tau:g}}}$"
            ax.plot(frame[xcol], frame[k] / base[k], ls, marker=mk, color=col,
                    lw=1.8, ms=4, label=lbl if ax is axR else None)
        ax.axhline(1.0, color="0.6", lw=0.8, ls=":")

    axL.set_xlabel(r"truncation $\psi$  (applied to EVERY sample)")
    axL.set_ylabel(rf"metric / its value at $\psi$={args.psi_clean:g}")
    axL.set_title("global: the defect is everywhere", fontsize=10)
    axT = axL.twinx()
    axT.plot(g["psi"], g["fid"], color="#111111", lw=0.9, ls=":", alpha=0.55)
    axT.set_ylabel("FID, raw (dotted)", fontsize=8, color="0.3")
    axT.tick_params(axis="y", labelsize=7, colors="0.3")

    axR.set_xscale("symlog", linthresh=float(min(a for a in rare["alpha"] if a > 0)))
    axR.set_xlabel(rf"$\alpha$: fraction drawn at $\psi$={args.psi_bad:g}"
                   rf"  (rest at $\psi$={args.psi_clean:g})")
    axR.set_title(r"rare: the same defect, confined to $\alpha$", fontsize=10)
    axR.legend(fontsize=7.5, ncol=2, framealpha=0.92, loc="best")

    fig.suptitle("one checkpoint, one reference set, one feature space, one scorer -- "
                 "only the RATE of the defect differs", fontsize=9.5, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    p.add_argument("--psi-clean", type=float, default=0.7,
                   help="The clean half. 0.7 rather than 1.0 so the baseline is "
                        "unambiguously clean: the psi sweep's own panel shows psi = 1.0 "
                        "already holds destroyed samples at q = 0.999, which would put "
                        "an uncontrolled defect into the control.")
    p.add_argument("--psi-bad", type=float, default=1.5,
                   help="The contaminant. 1.5 is the far endpoint of the psi sweep, its "
                        "panel column is already in the repo, and its samples are "
                        "unrecognisable as faces -- so a metric that misses them is "
                        "missing something indefensible rather than something hard.")
    p.add_argument("--n", type=int, default=9500)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--ref-seed", type=int, default=0)
    p.add_argument("--split", default="train")
    p.add_argument("--backbone", default="inception")
    p.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS)
    p.add_argument("--tau", type=float, default=0.10)
    p.add_argument("--score-k", type=int, default=5)
    p.add_argument("--knn-stat", choices=["mean", "kth"], default="mean")
    p.add_argument("--no-l2", action="store_true")
    p.add_argument("--prdc-k", type=int, default=5)
    p.add_argument("--no-prdc", action="store_true")
    p.add_argument("--quantiles", type=float, nargs="+", default=TS.DEFAULT_QUANTILES)
    p.add_argument("--per-quantile", type=int, default=3)
    p.add_argument("--fid-tol", type=float, default=1.0,
                   help="For the panel: the largest alpha whose |dFID| stays within "
                        "this PERCENTAGE of the psi sweep's FID range is the alpha "
                        "'FID cannot see', and is the cell the panel shows.")
    p.add_argument("--endpoint-tol", type=float, default=1e-6,
                   help="CHECK A's relative tolerance. Generation is bitwise "
                        "deterministic for a fixed batch, so the endpoints should agree "
                        "to round-off; a loose value here would defeat the check.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embed-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--devices", nargs="+", default=["cuda:0"])
    p.add_argument("--pkl", default=PKL)
    p.add_argument("--sg3", default=SG3)
    p.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    p.add_argument("--sweep-in", default=os.path.join(REPO, "output", "truncation"),
                   help="The finished psi sweep. Its psi_clean and psi_bad rows ARE "
                        "this experiment's endpoints (CHECK A) and its FID range sets "
                        "the scale every 'flat' claim here is measured against.")
    p.add_argument("--ref-fid-tol", type=float, default=0.05)
    p.add_argument("--out", default=os.path.join(REPO, "output", "truncation_mixture"))
    p.add_argument("--fig-out", default=os.path.join(REPO, "figures"))
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--force", action="store_true", help="Re-embed, ignoring the cache.")
    args = p.parse_args()
    # attributes truncation_sweep's helpers read off args
    args.no_save_scores, args.save_features, args.suffix = True, None, ""
    args.real_column, args.pair, args.pair_rule = True, None, "min-dfid"

    set_determinism()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.fig_out, exist_ok=True)
    device = args.devices[0]
    taus = sorted(set(float(t) for t in args.taus))
    if args.tau not in taus:
        raise SystemExit(f"--tau {args.tau} is not among --taus {taus}")
    keys = {}
    for t in taus:
        keys.setdefault(tkey(t), []).append(t)
    if any(len(v) > 1 for v in keys.values()):
        raise SystemExit(f"--taus collide under the 2dp column convention: "
                         f"{ {k: v for k, v in keys.items() if len(v) > 1} }")
    alphas = sorted(set(float(a) for a in args.alphas))
    t0 = time.time()

    seeds = np.arange(args.seed0, args.seed0 + args.n, dtype=np.int64)
    print(f"[mix] psi_clean={args.psi_clean:g} psi_bad={args.psi_bad:g} "
          f"alphas={alphas} n={args.n} seeds={sha(seeds)}", flush=True)

    feats = get_features(args, seeds)
    f_ref = feats["ref"]
    f_clean = feats[f"{args.psi_clean:g}"]
    f_bad = feats[f"{args.psi_bad:g}"]
    for nm, f in (("ref", f_ref), ("clean", f_clean), ("bad", f_bad)):
        if f.shape[0] != args.n:
            raise SystemExit(f"[mix] {nm} has {f.shape[0]} rows, expected {args.n}")
    TS.check_reference_cache(args, f_ref, device)

    # ---- the reference side, computed once, exactly as the psi sweep ----
    R = feature_view(f_ref, not args.no_l2)
    Rt = torch.as_tensor(R, device=device)
    ref_stats = ReferenceStats(f_ref, device=device)
    s_ref, ref_agg = reference_tail(R, Rt, args, device, taus)
    ref_radii = None if args.no_prdc else knn_radii(f_ref, args.prdc_k, device)

    # ---- per-sample scores of the two pools, ONCE ----
    # A cell's score vector is a slice-and-concatenate of these two: A_knn(x)
    # depends on x and the FIXED reference set alone, so a sample's score does
    # not depend on which cell it lands in. The same identity the (alpha, delta)
    # grid rests on, and it is what makes |alpha| cells cost two passes.
    s_clean = knn_score(feature_view(f_clean, not args.no_l2), Rt, args.score_k,
                        device, stat=args.knn_stat)
    s_bad = knn_score(feature_view(f_bad, not args.no_l2), Rt, args.score_k,
                      device, stat=args.knn_stat)
    print(f"[mix] pools scored ({time.time()-t0:.0f}s)", flush=True)

    rows = []
    for a in alphas:
        n_bad = int(np.ceil(a * args.n))
        n_clean = args.n - n_bad
        # THE NESTED PARTITION: the LAST n_bad seeds are the swapped block, so
        # growing alpha only ever adds to it and adjacent cells differ by the
        # newly swapped samples alone.
        f = np.concatenate([f_clean[:n_clean], f_bad[n_clean:]], 0)
        s = np.concatenate([s_clean[:n_clean], s_bad[n_clean:]])
        bad = np.zeros(args.n, dtype=bool)
        bad[n_clean:] = True
        assert len(f) == len(s) == args.n and int(bad.sum()) == n_bad

        agg = aggregate_both(s, taus)
        row = {"alpha": a, "n": args.n, "n_bad": n_bad,
               "fid": ref_stats.frechet_distance(f)}
        if not args.no_prdc:
            row.update(compute_prdc(f_ref, f, nearest_k=args.prdc_k, device=device,
                                    real_radii=ref_radii))
        row.update(knn_mean=agg["mean"] / ref_agg["mean"], knn_mean_raw=agg["mean"])
        for t in taus:
            kt = tkey(t)
            row[f"knn_tail_{kt}"] = agg[kt] / ref_agg[kt]
            row[f"knn_tail_raw_{kt}"] = agg[kt]
            row[f"ref_tail_{kt}"] = ref_agg[kt]
            # what the tail window is actually made of -- the mechanism, not the effect
            row[f"tail_purity_{kt}"] = tail_purity(s, bad, t)
        row["auroc"] = auroc(s, bad)
        row.update(psi_clean=args.psi_clean, psi_bad=args.psi_bad,
                   score_k=args.score_k, seeds_sha=sha(seeds))
        rows.append(row)
        np.save(os.path.join(args.out, f"scores_alpha{akey(a)}.npy"), s)
        np.save(os.path.join(args.out, f"labels_alpha{akey(a)}.npy"), bad)
        print(f"[mix] alpha={a:<6g} n_bad={n_bad:<5d} FID={row['fid']:7.3f}  "
              f"P={row.get('precision', float('nan')):.4f}  "
              f"mean={row['knn_mean']:.4f}  tail@{args.tau:g}="
              f"{row[f'knn_tail_{tkey(args.tau)}']:.4f}  "
              f"AUROC={row['auroc']:.3f}  "
              f"tail purity={row[f'tail_purity_{tkey(args.tau)}']:.3f}", flush=True)

    head = ["alpha", "n", "n_bad", "fid"]
    if not args.no_prdc:
        head += ["precision", "recall", "density", "coverage"]
    head += ["knn_mean", "knn_mean_raw", "auroc"]
    df = pd.DataFrame(rows)
    df = df[head + [c for c in df.columns if c not in head]]
    csv = os.path.join(args.out, "mixture.csv")
    df.to_csv(csv, index=False)
    print(f"[mix] {len(df)} cells -> {csv}", flush=True)

    check_endpoints(df, args)

    g = pd.read_csv(os.path.join(args.sweep_in, "truncation.csv"),
                    float_precision="round_trip")
    pred = predictions(df, g, args)
    pred.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    print("\n[mix] pre-registered predictions:")
    tail_col = f"knn_tail_{tkey(args.tau)}"
    for _, r in pred.iterrows():
        print(f"  alpha={r['alpha']:<6g} dFID={r['d_fid']:6.3f} "
              f"({r['d_fid_pct_of_psi_range']:5.2f}% of the psi sweep's FID range)  "
              f"dP={r['d_precision']:+.4f} (bound {r['precision_bound_alpha']:g}, "
              f"holds={r['P2_holds']})  dMean={r['d_knn_mean']:.4f}  "
              f"dTail={r['d_knn_tail']:.4f}  tail/mean={r['tail_over_mean']:5.1f}x")

    # Drawn by plot_truncation_pair, which reads the two finished runs off disk --
    # so the figure can be redrawn, or re-tau'd, without re-running either
    # experiment. See its docstring for why it is small multiples and not one
    # pair of axes.
    import plot_truncation_pair as PP
    pp = argparse.Namespace(sweep_in=args.sweep_in, mix_in=args.out,
                            taus=[args.tau], out=args.fig_out, dpi=args.dpi,
                            no_match_alpha=False)
    print(f"[mix] figure -> {PP.draw(pp)}", flush=True)

    # ---- the panel: the largest alpha FID cannot see ----
    frange = float(g["fid"].max() - g["fid"].min()) or 1.0
    base_fid = float(df[np.isclose(df["alpha"], 0.0)]["fid"].iloc[0])
    unseen = [float(r["alpha"]) for _, r in df.iterrows()
              if 0 < r["alpha"] < 1 and 100 * abs(r["fid"] - base_fid) / frange <= args.fid_tol]
    if not unseen:
        print("[mix] every alpha moved FID beyond --fid-tol; no panel drawn.")
    else:
        a = max(unseen)
        n_bad = int(np.ceil(a * args.n))
        n_clean = args.n - n_bad
        s = np.load(os.path.join(args.out, f"scores_alpha{akey(a)}.npy"))
        bad = np.load(os.path.join(args.out, f"labels_alpha{akey(a)}.npy"))
        print(f"[mix] panel at alpha={a:g} ({n_bad} bad samples, "
              f"dFID={abs(df[np.isclose(df.alpha,a)]['fid'].iloc[0]-base_fid):.3f} = "
              f"{100*abs(df[np.isclose(df.alpha,a)]['fid'].iloc[0]-base_fid)/frange:.2f}% "
              f"of the psi sweep's FID range)", flush=True)
        quantiles = sorted(set(float(q) for q in args.quantiles))
        per = args.per_quantile
        cells, index = {}, []
        for label, sv in (("clean", s_clean), ("mix", s)):
            rq = quantile_rows(sv, quantiles, per)
            flat = [ri for q in quantiles for ri in rq[q]]
            if label == "clean":
                got = replay(args, args.psi_clean, seeds, flat, device)
                origin = {k: args.psi_clean for _, k in flat}
            else:
                # a cell's row i is a psi_bad sample iff i >= n_clean, and its
                # pixels come from the psi_bad pass at the SAME seed -- replayed
                # in the batch it was generated in, so it is the ranked image
                lo = [ri for ri in flat if ri[1] < n_clean]
                hi = [ri for ri in flat if ri[1] >= n_clean]
                got = {}
                if lo:
                    got.update(replay(args, args.psi_clean, seeds, lo, device))
                if hi:
                    got.update(replay(args, args.psi_bad, seeds, hi, device))
                origin = {k: (args.psi_bad if k >= n_clean else args.psi_clean)
                          for _, k in flat}
            for q in quantiles:
                cells[(label, q)] = [
                    (got[k][0], f"#{r}" + (f"  $\\psi$={args.psi_bad:g}"
                                           if origin[k] == args.psi_bad else ""))
                    for r, k in rq[q]]
                for r, k in rq[q]:
                    index.append({"set": label, "alpha": a if label == "mix" else 0.0,
                                  "quantile": q, "rank": r, "seed": int(seeds[k]),
                                  "psi": origin[k], "knn_score": float(sv[k]),
                                  "is_bad": bool(label == "mix" and k >= n_clean)})
        rq = quantile_rows(s_ref, quantiles, per)
        flat = [ri for q in quantiles for ri in rq[q]]
        real = real_images(args, flat)
        for q in quantiles:
            cells[("real", q)] = [(real[k][0], f"#{r}") for r, k in rq[q]]
            for r, k in rq[q]:
                index.append({"set": "real", "alpha": np.nan, "quantile": q, "rank": r,
                              "seed": real[k][1], "psi": np.nan,
                              "knn_score": float(s_ref[k]), "is_bad": False})
        cols = [("clean", rf"$\alpha$=0  ($\psi$={args.psi_clean:g} only)"),
                ("mix", rf"$\alpha$={a:g}  ({n_bad} of {args.n} at $\psi$"
                        rf"={args.psi_bad:g})"),
                ("real", "real CelebA-HQ")]
        figure_panel(cells, cols, quantiles, per, args,
                     os.path.join(args.fig_out, "mixture_panel.png"))
        pd.DataFrame(index).to_csv(os.path.join(args.out, "panel_index.csv"), index=False)

    print(f"\n[mix] done in {(time.time()-t0)/60:.1f} min -> {args.out}, "
          f"{args.fig_out}/truncation_global_vs_rare.png")


if __name__ == "__main__":
    main()
