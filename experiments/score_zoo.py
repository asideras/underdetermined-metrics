"""Phase 2 of the zoo: score every model in every space, from the saved features.

No generator is loaded and no image is opened. This reads the arrays
``generate_zoo.py`` wrote and produces the table:

    FD, precision, recall, density, coverage        the four established answers
    A_knn mean                                      the same per-sample score,
                                                    averaged -- the E[A(x)] + C
                                                    family the appendix unifies
    A_knn CVaR_tau, tau in {0.01, 0.02, 0.05, 0.1}  the method

for each of ``inception``, ``clip``, ``dinov2``.

WHAT THE THREE COLUMN GROUPS ARE FOR. FD is one number and cannot say which of
fidelity and diversity moved. P/R/D/C is the established two-number answer and
CAN, which is why it is the honest competitor here rather than a foil. Both are
means over Pg, so both are bounded in what a rare defect can do to them; the
CVaR column is the same per-sample score under a different aggregator, and the
comparison between ``knn_mean`` and ``knn_cvar`` is a comparison of AGGREGATORS
on one array, with the extractor, the scorer and k all held fixed.

CALIBRATION. A raw CVaR is in the units of a distance in some feature space and
is not comparable across backbones, so every A_knn column is also reported
divided by the SAME aggregate of the reference set's own leave-one-out scores.
A calibrated value of 1.0 means "this model's worst tau looks exactly as unlike
the reference set as the reference set's own worst tau does" -- which is the only
reading under which an Inception number and a DINOv2 number can sit in one table.
Both forms are written; the raw one is ``*_raw``.

THREE THINGS ARE HELD IDENTICAL TO THE REST OF THE REPO, and are imported rather
than restated, so that a zoo row is comparable to a sweep row:

  * the scorer, ``aggregation_2x2.knn_score`` -- A_knn with k = 5, mean of the k
    distances, leave-one-out BY INDEX on the reference side;
  * the aggregators, ``aggregation_2x2.aggregate_both`` -- which is also where
    CHECK 1 lives: CVaR at tau = 1 must equal the mean, and it is asserted on
    every call rather than spot-checked;
  * the feature view -- L2 to the sphere for A_knn, RAW for FD and for PRDC's
    manifold balls, exactly as truncation_sweep.py splits them.

Run::

    ./scripts/model_zoo.sh          # generates, then scores
    python experiments/score_zoo.py --out output/model_zoo

Outputs, under ``--out``::

    metrics.csv        one row per (model, backbone) -- the long form
    metrics_wide.csv   one row per model, columns {backbone}_{metric}
    scores/<model>_<backbone>.npy   the per-sample A_knn vector behind every
                                    aggregate, so panel_zoo.py ranks the SAME
                                    numbers the table reports rather than its own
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

from aggregation_2x2 import aggregate_both, cvar, knn_score, tkey
from generate_zoo import BACKBONES, feat_path
from model_zoo import DEFAULT_MODELS, get_spec

#: The taus the method is reported at, plus 1.0.
#:
#: 1.0 is not a fifth operating point -- CVaR at tau = 1 IS the mean, so it is
#: the control that says the tail columns differ from the mean column because of
#: WHERE they look and not because of how they are computed. aggregate_both
#: asserts the identity whenever 1.0 is in the list, which is why it is left in
#: by default rather than being a separate check.
DEFAULT_TAUS = [0.01, 0.02, 0.05, 0.10, 1.00]

#: The taus that appear in the headline table. 1.0 is dropped from it because it
#: is the mean column under another name.
REPORT_TAUS = [0.01, 0.02, 0.05, 0.10]


def feature_view(A: np.ndarray, l2: bool) -> np.ndarray:
    """The repo's feature view for A_knn: L2 to the sphere, nothing fitted."""
    A = np.asarray(A, dtype=np.float32)
    if l2:
        A = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None)
    return A


def reference_tail(R: np.ndarray, Rt, k: int, device: str, taus, stat: str) -> tuple:
    """s_ref and its aggregates: the denominator every calibrated column divides by.

    Computed once per backbone. It depends on the reference set alone, so a
    per-model recomputation could only introduce a difference between rows that
    is not a difference between models.

    Both halves of truncation_sweep.py's CHECK 2 are kept, because a silent
    failure here rescales every calibrated number in the file: nothing may
    survive at distance 0 (which would mean a duplicate row stood in for the
    point itself), and the leave-one-out score must be STRICTLY above the naive
    one, which it can only be if a zero was actually removed.
    """
    s_ref = knn_score(R, Rt, k, device, self_offset=0, stat=stat)
    assert (s_ref > 0).all(), \
        f"{(s_ref <= 0).sum()} reference scores are 0 after excluding the self-match: " \
        f"duplicate rows in the reference set"
    naive = knn_score(R[:256], Rt, k, device, stat=stat)
    assert (s_ref[:256] > naive).all(), \
        "leave-one-out did not change the reference scores -- the self-match was not excluded"
    return s_ref, aggregate_both(s_ref, taus)


def score_backbone(backbone: str, models: list, args) -> list:
    """Every model's row in ONE feature space.

    The reference-side quantities -- the Gaussian, the manifold radii, the
    leave-one-out tail -- are built once here and shared by every model, which is
    both the only affordable arrangement (a 10k x 10k distance matrix per model
    per metric otherwise) and the only correct one: they are properties of Pr,
    which does not change between rows.
    """
    device = args.device
    p_real = feat_path(args.out, "real", backbone)
    if not os.path.exists(p_real):
        raise SystemExit(f"[score] no reference features at {p_real}. Run generate_zoo.py")
    f_ref = np.load(p_real).astype(np.float32)

    t0 = time.time()
    ref_stats = ReferenceStats(f_ref, device=device)
    # PRDC's real-side radii on RAW features: a manifold ball on the sphere is a
    # different object from one in the ambient space, and raw is what
    # sweep_grid.py scores PRDC on.
    ref_radii = None if args.no_prdc else knn_radii(f_ref, args.prdc_k, device)
    R = feature_view(f_ref, not args.no_l2)
    Rt = torch.as_tensor(R, device=device)
    s_ref, ref_agg = reference_tail(R, Rt, args.score_k, device, args.taus, args.knn_stat)
    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)
    np.save(os.path.join(args.out, "scores", f"real_{backbone}.npy"), s_ref)
    print(f"[score] {backbone}: reference ready, n={len(f_ref)} dim={f_ref.shape[1]} "
          f"({time.time()-t0:.0f}s)", flush=True)

    rows = []
    for model in models:
        p = feat_path(args.out, model, backbone)
        if not os.path.exists(p):
            raise SystemExit(f"[score] no features for {model} in {backbone} at {p}")
        f = np.load(p).astype(np.float32)
        if f.shape[1] != f_ref.shape[1]:
            raise SystemExit(f"[score] {model}/{backbone}: dim {f.shape[1]} against "
                             f"reference {f_ref.shape[1]}")
        if len(f) != len(f_ref):
            raise SystemExit(
                f"[score] {model}/{backbone}: {len(f)} samples against a reference of "
                f"{len(f_ref)}. FD is biased by sample size and the two are not "
                f"comparable at different n.")
        t1 = time.time()
        spec = get_spec(model)

        # FD on the RAW features -- that is what FD is. The L2 view is applied
        # only to the score, so the FD column and the A_knn columns differ by the
        # statistic and by nothing about the features either one would not
        # normally use.
        fd = ref_stats.frechet_distance(f)
        s = knn_score(feature_view(f, not args.no_l2), Rt, args.score_k, device,
                      stat=args.knn_stat)
        np.save(os.path.join(args.out, "scores", f"{model}_{backbone}.npy"), s)
        # ONE array, aggregated every way. CHECK 1 (CVaR_1 == mean) is inside.
        agg = aggregate_both(s, args.taus)
        per_sample = None

        row = {"model": model, "backbone": backbone, "label": spec.label,
               "family": spec.family, "arch": spec.arch, "source": spec.source,
               "n": len(f), "n_ref": len(f_ref), "dim": int(f.shape[1]),
               "fd": fd,
               "knn_mean": agg["mean"] / ref_agg["mean"], "knn_mean_raw": agg["mean"]}
        if not args.no_prdc:
            pr = compute_prdc(f_ref, f, nearest_k=args.prdc_k, device=device,
                              real_radii=ref_radii, return_per_sample=args.bootstrap > 0)
            per_sample = pr.pop("per_sample", None)
            row.update(pr)
            if per_sample is not None:
                # The vectors must reduce to the numbers in the table, or the
                # bootstrap would be putting an interval around a different
                # statistic than the one being reported.
                for k in ("precision", "density"):
                    assert abs(per_sample[k].mean() - row[k]) < 1e-12, \
                        f"{model}/{backbone}: per-sample {k} does not reduce to {row[k]}"
                np.savez(os.path.join(args.out, "scores",
                                      f"{model}_{backbone}_persample.npz"),
                         precision=per_sample["precision"],
                         density=per_sample["density"], knn=s)
        for t in args.taus:
            kt = tkey(t)
            row[f"knn_cvar_{kt}"] = agg[kt] / ref_agg[kt]
            row[f"knn_cvar_raw_{kt}"] = agg[kt]
            row[f"ref_cvar_{kt}"] = ref_agg[kt]
        row.update(score_k=args.score_k, prdc_k=args.prdc_k,
                   l2=not args.no_l2, knn_stat=args.knn_stat)
        rows.append(row)

        extra = ("" if args.no_prdc else
                 f"  P={row['precision']:.3f} R={row['recall']:.3f} "
                 f"D={row['density']:.3f} C={row['coverage']:.3f}")
        cv = "  ".join(f"CVaR{t:g}={row[f'knn_cvar_{tkey(t)}']:.3f}" for t in REPORT_TAUS)
        print(f"[score] {backbone:9s} {model:18s} FD={fd:8.3f}{extra}  "
              f"mean={row['knn_mean']:.3f}  {cv}   ({time.time()-t1:.0f}s)", flush=True)
    return rows


# ---------------------------------------------------------------------------
# The ranking inversion, and whether it survives resampling.
#
# THE CLAIM THIS MACHINERY EXISTS TO TEST. Precision and density are means of
# BOUNDED per-sample quantities; CVaR_tau is a tail mean of the same per-sample
# score. So they disagree about which of two models is better exactly when the
# two score distributions CROSS -- one model with the better bulk and the fatter
# tail. That is not a curiosity, it is the paper's thesis stated as an ordering:
# a practitioner reading precision alone would ship the wrong model.
#
# An inversion that sits inside sampling noise is not a result, and at n = 10000
# the differences in play are small. Hence the bootstrap: every quantity here is
# a function of per-sample vectors, so resampling the GENERATED set with
# replacement answers the question actually being asked -- would another 10k
# samples from these two models reverse the ordering?
#
# The two models are resampled INDEPENDENTLY, because they are independent
# sample sets. The reference set is held fixed rather than resampled: it is the
# same Pr for both models, it is what every column is measured against, and
# resampling it would widen every interval with a component that cannot change
# an ordering between two models scored against it.
# ---------------------------------------------------------------------------
#: Orientation of every metric that can take part in an inversion: +1 where a
#: LARGER value is a better model, -1 where a smaller one is. A_knn is a distance
#: to the real data, so its CVaR and mean are -1; precision and density are +1.
#: Nothing in the inversion search hard-codes a direction -- it reads this.
BETTER = {"precision": +1, "density": +1, "recall": +1, "coverage": +1,
          "fd": -1, "knn_mean": -1}


def _boot_stats(ps: dict, taus, n_boot: int, rng) -> dict:
    """Bootstrap distribution of every per-sample statistic for ONE model.

    One index draw per replicate, shared by all three vectors, because they are
    aligned per sample: resampling precision and CVaR under different draws
    would break the pairing that makes their disagreement meaningful.
    """
    n = len(ps["knn"])
    out = {k: np.empty(n_boot) for k in ("precision", "density", "knn_mean")}
    for t in taus:
        out[f"knn_cvar_{tkey(t)}"] = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out["precision"][b] = ps["precision"][idx].mean()
        out["density"][b] = ps["density"][idx].mean()
        s = ps["knn"][idx]
        # RAW here, where the table's column is divided by the reference tail.
        # Only the SIGN of a between-model difference is ever read off these, and
        # the calibration is one positive constant per (backbone, tau) shared by
        # every model -- so it cannot flip a sign, and the bootstrap agrees with
        # the table it is quantifying.
        out["knn_mean"][b] = s.mean()
        for t in taus:
            out[f"knn_cvar_{tkey(t)}"][b] = cvar(s, t)
    return out


def bootstrap_all(models: list, backbones: list, args) -> dict:
    """``(model, backbone) -> {metric: bootstrap sample}``, from the saved vectors."""
    rng = np.random.default_rng(args.boot_seed)
    boot = {}
    for be in backbones:
        for m in models:
            p = os.path.join(args.out, "scores", f"{m}_{be}_persample.npz")
            if not os.path.exists(p):
                continue
            with np.load(p) as z:
                ps = {k: z[k] for k in ("precision", "density", "knn")}
            boot[(m, be)] = _boot_stats(ps, args.taus, args.bootstrap, rng)
        print(f"[score] {be}: bootstrapped {args.bootstrap} replicates for "
              f"{sum(1 for k in boot if k[1] == be)} models", flush=True)
    return boot


def find_inversions(df: pd.DataFrame, boot: dict, args) -> pd.DataFrame:
    """Every ordered pair the mean-aggregated metrics and CVaR disagree about.

    For a pair (A, B), a base metric M (precision or density) and a tail metric
    T (CVaR_tau), an inversion is: M says A is the better model and T says B is.
    Reported with the margin on both sides and, when the bootstrap ran, the
    fraction of replicates in which BOTH orderings hold simultaneously -- which
    is the number that says whether the inversion is a finding or a coin flip.
    """
    # knn_mean is included as a base metric, and it is the most important one
    # here rather than an afterthought. It IS CVaR at tau = 1, so a disagreement
    # between it and CVaR_0.01 is an inversion in which the extractor, the
    # scorer, k, the feature view and the samples are all identical and ONLY THE
    # AGGREGATOR differs -- the same isolation aggregation_2x2.py is built on. An
    # inversion against precision is the more striking headline; this one is the
    # more defensible claim, because nothing else could have caused it.
    base = [m for m in ("precision", "density", "knn_mean") if m in df.columns]
    tails = [f"knn_cvar_{tkey(t)}" for t in REPORT_TAUS]
    rows = []
    for be in args.backbones:
        sub = df[df["backbone"] == be].set_index("model")
        models = [m for m in args.models if m in sub.index]
        for i, A in enumerate(models):
            for B in models:
                if A == B:
                    continue
                for bm in base:
                    dm = (sub.at[A, bm] - sub.at[B, bm]) * BETTER[bm]
                    if dm <= 0:      # bm must prefer A, strictly
                        continue
                    for tm in tails:
                        dt = (sub.at[A, tm] - sub.at[B, tm]) * BETTER["knn_mean"]
                        if dt >= 0:  # and the tail must prefer B, strictly
                            continue
                        rec = {"backbone": be, "A": A, "B": B, "base_metric": bm,
                               "tail_metric": tm,
                               "base_A": sub.at[A, bm], "base_B": sub.at[B, bm],
                               "base_margin": abs(dm),
                               "tail_A": sub.at[A, tm], "tail_B": sub.at[B, tm],
                               "tail_margin": abs(dt)}
                        if (A, be) in boot and (B, be) in boot:
                            ba, bb = boot[(A, be)], boot[(B, be)]
                            hold = (((ba[bm] - bb[bm]) * BETTER[bm] > 0) &
                                    ((ba[tm] - bb[tm]) * BETTER["knn_mean"] < 0))
                            rec["boot_frac"] = float(hold.mean())
                            rec["boot_frac_base"] = float(
                                ((ba[bm] - bb[bm]) * BETTER[bm] > 0).mean())
                            rec["boot_frac_tail"] = float(
                                ((ba[tm] - bb[tm]) * BETTER["knn_mean"] < 0).mean())
                        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out) and "boot_frac" in out.columns:
        out = out.sort_values("boot_frac", ascending=False)
    return out


def report_inversions(inv: pd.DataFrame, args) -> None:
    """Print the inversions that survive the bootstrap, strongest first."""
    if not len(inv):
        print("\n[score] NO ranking inversions found. Precision and density agree "
              "with every CVaR_tau on every pair, in every space. That is a "
              "reportable outcome, not a failed run: on this roster the tail "
              "aggregator reorders nothing the mean aggregator did not.", flush=True)
        return
    strong = inv
    if "boot_frac" in inv.columns:
        strong = inv[inv["boot_frac"] >= args.boot_threshold]
    print(f"\n=== ranking inversions ({len(inv)} found, "
          f"{len(strong)} with bootstrap support >= {args.boot_threshold:g}) ===")
    print("  read as: <base> ranks A above B, but <tail> ranks B above A\n")
    for _, r in strong.head(args.max_report).iterrows():
        bf = f"  boot {r['boot_frac']:.3f}" if "boot_frac" in r else ""
        print(f"  [{r['backbone']}] {r['A']} vs {r['B']}\n"
              f"      {r['base_metric']:>10s}: {r['base_A']:.4f} > {r['base_B']:.4f} "
              f"(margin {r['base_margin']:.4f})\n"
              f"      {r['tail_metric']:>10s}: {r['tail_A']:.4f} > {r['tail_B']:.4f} "
              f"(margin {r['tail_margin']:.4f}, lower is better){bf}")
    if "boot_frac" in inv.columns and not len(strong):
        print(f"  none reached the threshold -- every inversion found is inside "
              f"sampling noise. Best support was {inv['boot_frac'].max():.3f}.")


def to_wide(df: pd.DataFrame, args) -> pd.DataFrame:
    """One row per model, columns ``{backbone}_{metric}``.

    The repo's own sweep schema, so the same plotting code reads a zoo table and
    a grid table. The long form stays the source of truth; this is the view.
    """
    keep = ["fd", "precision", "recall", "density", "coverage", "knn_mean"]
    keep = [c for c in keep if c in df.columns]
    keep += [f"knn_cvar_{tkey(t)}" for t in args.taus]
    ident = df.drop_duplicates("model").set_index("model")[
        ["label", "family", "arch", "source", "n", "n_ref"]]
    wide = ident.copy()
    for be in sorted(df["backbone"].unique(), key=lambda b: args.backbones.index(b)):
        sub = df[df["backbone"] == be].set_index("model")
        for c in keep:
            wide[f"{be}_{c}"] = sub[c]
    return wide.reset_index()


def print_table(df: pd.DataFrame, args) -> None:
    """The headline table, one block per backbone, models in roster order."""
    cols = [("FD", "fd", "{:9.3f}")]
    if not args.no_prdc:
        cols += [("P", "precision", "{:7.3f}"), ("R", "recall", "{:7.3f}"),
                 ("D", "density", "{:7.3f}"), ("C", "coverage", "{:7.3f}")]
    cols += [("mean", "knn_mean", "{:7.3f}")]
    cols += [(f"CVaR{t:g}", f"knn_cvar_{tkey(t)}", "{:8.3f}") for t in REPORT_TAUS]
    width = max(len(m) for m in df["model"])
    for be in args.backbones:
        sub = df[df["backbone"] == be]
        if not len(sub):
            continue
        print(f"\n=== {be} " + "=" * (width + 8 * len(cols) - len(be) - 5))
        head = " " * width + "".join(f"{h:>9s}" for h, _, _ in cols)
        print(head)
        for _, r in sub.iterrows():
            line = f"{r['model']:<{width}s}"
            for _, k, fmt in cols:
                line += f"{fmt.format(r[k]):>9s}" if k in r else " " * 9
            print(line)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--backbones", nargs="+", default=BACKBONES)
    p.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS,
                   help="Tail fractions for CVaR. 1.0 is kept because CVaR_1 IS the "
                        "mean, and aggregate_both asserts it -- it is the control on "
                        "the aggregator, not a fifth operating point.")
    p.add_argument("--score-k", type=int, default=5,
                   help="k for A_knn. 5, as in aggregation_2x2.py.")
    p.add_argument("--knn-stat", choices=["mean", "kth"], default="mean")
    p.add_argument("--prdc-k", type=int, default=5,
                   help="Manifold neighbourhood for P/R/D/C. 5 is Naeem et al.'s "
                        "default. Unrelated to --score-k despite the shared value: "
                        "this k sizes a manifold ball, that one sizes A_knn.")
    p.add_argument("--no-prdc", action="store_true",
                   help="Skip P/R/D/C. It is the honest competitor, so it is on.")
    p.add_argument("--no-l2", action="store_true",
                   help="Skip L2 normalisation for A_knn. Default matches the 2x2.")
    p.add_argument("--bootstrap", type=int, default=1000,
                   help="Bootstrap replicates over the GENERATED set. An inversion "
                        "inside sampling noise is not a result, and at n=10000 the "
                        "margins in play are small. 0 disables it.")
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--boot-threshold", type=float, default=0.95,
                   help="Fraction of replicates in which BOTH orderings must hold "
                        "for an inversion to be reported as supported.")
    p.add_argument("--max-report", type=int, default=25,
                   help="Inversions printed. All of them go to inversions.csv.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=os.path.join(REPO, "output", "model_zoo"))
    args = p.parse_args()

    t0 = time.time()
    rows = []
    for be in args.backbones:
        rows += score_backbone(be, args.models, args)
    df = pd.DataFrame(rows)
    # Roster order, not alphabetical: the three StyleGAN psi values are the
    # calibration bar and only read as one if they stay adjacent and in order.
    df["_m"] = df["model"].map({m: i for i, m in enumerate(args.models)})
    df["_b"] = df["backbone"].map({b: i for i, b in enumerate(args.backbones)})
    df = df.sort_values(["_b", "_m"]).drop(columns=["_m", "_b"])

    df.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    to_wide(df, args).to_csv(os.path.join(args.out, "metrics_wide.csv"), index=False)
    print_table(df, args)

    boot = {}
    if args.bootstrap > 0 and not args.no_prdc:
        boot = bootstrap_all(args.models, args.backbones, args)
    inv = find_inversions(df, boot, args)
    inv.to_csv(os.path.join(args.out, "inversions.csv"), index=False)
    report_inversions(inv, args)

    print(f"\n[score] {len(df)} rows in {time.time()-t0:.0f}s -> "
          f"{os.path.join(args.out, 'metrics.csv')}", flush=True)
    print(f"[score] {len(inv)} inversion(s) -> "
          f"{os.path.join(args.out, 'inversions.csv')}", flush=True)


if __name__ == "__main__":
    main()
