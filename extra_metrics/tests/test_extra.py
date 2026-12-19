"""Pin the two new metrics before any sweep runs.

    python extra_metrics/tests/test_extra.py            # the default: ood-faces/dinov2
    python extra_metrics/tests/test_extra.py --n 4000    # a slower, closer-to-real check

Four groups of checks, in the order of extra_metrics/README.md section 4.3.

1. TOPP&R AGAINST THE PACKAGE. ``top_pr.compute_top_pr`` is deterministic end to
   end -- ``Fix_seed(42)`` reseeds numpy INSIDE the call, before the only draws it
   makes -- so this is an equality test, not a distributional one. Two passes:

     a. the deterministic parts (projection, both bandwidths, all four KDE
        vectors) to float tolerance;
     b. the full scores with this module's bootstrap replaced by a replay of the
        package's own numpy stream, which pins c_X, c_Y, TopP and TopR exactly.

   Then, because the production sweep draws its own resamples, the same cells are
   scored with 20 different bootstrap seeds and the package's value is required to
   sit inside that spread -- which also measures how much bootstrap noise a cell
   carries, the thing common random numbers exist to keep out of the slopes.

   Run at --n 2000 by default: a package call is O(n^2) in python and takes ~50 s
   at the sweep's n = 9500, and nothing being compared here depends on n.

2. SANITY LIMITS at (alpha, delta) = (0, 0), where the generated set is a fresh
   disjoint draw from Pr (``ref`` is inlier[:N], the degradation pool inlier[N:2N]).
   All four scores must be ~1.

3. THE CLOSED FORM for IP_alpha away from that corner (README section 3.3).

4. THE CELL ORDERING -- that the hallucinations really are the LAST n_anomalies
   rows of the generated set, which is what ``topp_halluc_kept`` reads.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.dirname(HERE)
REPO = os.path.dirname(EXTRA)
sys.path.insert(0, REPO)
sys.path.insert(0, EXTRA)
sys.path.insert(0, os.path.join(REPO, "tailgen", "experiments"))

import alpha_pr
import topp_r
from cache_features import cache_paths, dkey
from tailgen.metrics.registry import METRICS, Ctx, ReferenceStats, knn_radii
import register  # noqa: F401  -- registers toppr/apbr

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def rel(a, b) -> float:
    """max|a - b| relative to the SCALE of the vectors, not per element.

    A per-element ratio is the wrong measure for the projected features: a
    1024-term float32 dot product that happens to land near zero carries a large
    relative error and no information. Every quantity compared here is used
    against others of its own magnitude, so the scale-relative error is what
    matters.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b)) / den)


# ---------------------------------------------------------------------------
# the package's own bootstrap stream, replayed
# ---------------------------------------------------------------------------

def package_boot_weights(n_real: int, n_fake: int, device):
    """The 10 + 10 resamples ``compute_top_pr`` draws, in its order.

    ``Fix_seed(42)`` seeds numpy at the top of the call; the d > 3 branch then
    makes no numpy draw until ``confband_est`` on the real side, whose ten
    ``np.random.choice`` calls are followed immediately by the fake side's ten.
    Replaying that stream here turns the comparison into an exact one.
    """
    np.random.seed(42)
    out = []
    for n in (n_real, n_fake):
        w = np.zeros((n, topp_r.N_BOOT), dtype=np.float64)
        for j in range(topp_r.N_BOOT):
            idx = np.random.choice(np.arange(n), size=n, replace=True)
            w[:, j] = np.bincount(idx, minlength=n)
        out.append(torch.as_tensor(w, device=device))
    return out


def mine_full(f_ref, f_fake, device, boot_ref=None, boot_fake=None, z=None):
    """TopP&R from this module, with the bootstrap weights optionally forced.

    ``z`` substitutes a pair of already-projected feature matrices. The package
    projects in float32; this module upcasts first and does the 1024-term dot
    product in float64, which is the more accurate of the two but means the
    inputs to everything downstream differ at the float32 level. Passing the
    package's own projected features isolates the KDE and band arithmetic from
    that difference, so it can be pinned at float64 tolerance instead of 1e-4.
    """
    if z is not None:
        z_r = torch.as_tensor(np.asarray(z[0], np.float64), device=device)
        z_f = torch.as_tensor(np.asarray(z[1], np.float64), device=device)
    else:
        w = topp_r.projection_weight(f_ref.shape[1])
        z_r = topp_r.project(f_ref, w, device)
        z_f = topp_r.project(f_fake, w, device)
    h_r = topp_r._balloon(z_r)
    h_f = topp_r._balloon(z_f)
    if boot_ref is None:
        boot_ref = topp_r.boot_weights(len(z_r), topp_r.BOOT_SEED_REF, device)
    if boot_fake is None:
        boot_fake = topp_r.boot_weights(len(z_f), topp_r.BOOT_SEED_FAKE, device)
    c_r, p_at_r = topp_r.confband(z_r, h_r, boot_ref)
    c_f, q_at_f = topp_r.confband(z_f, h_f, boot_fake)
    q_at_r, _ = topp_r._kde(z_f, z_r, h_f)
    p_at_f, _ = topp_r._kde(z_r, z_f, h_r)
    supp_p, supp_q = p_at_r > c_r, q_at_f > c_f
    topp = float((supp_q & (p_at_f > c_r)).sum()) / float(supp_q.sum())
    topr = float((supp_p & (q_at_r > c_f)).sum()) / float(supp_p.sum())
    return dict(z_r=z_r, z_f=z_f, h_r=h_r, h_f=h_f, c_r=c_r, c_f=c_f,
                p_at_r=p_at_r, q_at_f=q_at_f, q_at_r=q_at_r, p_at_f=p_at_f,
                topp=topp, topr=topr)


def package_parts(f_ref, f_fake, gamma=topp_r.SIG_LEVEL):
    """Everything the package computes internally, re-run with its own code.

    Not a reimplementation: each line below calls the installed ``top_pr``
    functions in the order ``compute_top_pr`` calls them, so what is compared is
    the package's arithmetic.
    """
    from top_pr import top_pr as T
    real = torch.tensor(np.asarray(f_ref, np.float32))
    fake = torch.tensor(np.asarray(f_fake, np.float32))
    T.Fix_seed(T.SEED)
    proj = torch.nn.Linear(real.size()[1], 32, bias=False).eval()
    torch.manual_seed(99)
    torch.nn.init.xavier_normal_(proj.weight)
    for p in proj.parameters():
        p.requires_grad_(False)
    zr = proj(real).detach().cpu().numpy()
    zf = proj(fake).detach().cpu().numpy()

    from scipy.spatial import distance
    k = zr.shape[1] * 5

    def balloon(a):
        dist = distance.cdist(a, a, metric="euclidean")[:-k, ]
        est = np.array([sorted(dist[i, (i + 1):])[k - 1] for i in range(len(dist))])
        est = sorted(est)
        return est[int(len(est) * 0.5) - 1]

    h_r, h_f = balloon(zr), balloon(zf)
    c_r, s_rr = T.confband_est(data=zr, h=h_r, alpha=gamma, kernel="cosine", p_val=True)
    c_f, s_ff = T.confband_est(data=zf, h=h_f, alpha=gamma, kernel="cosine", p_val=True)
    s_rg = T.compact_KDE(zf, zr, h_f, kernel="cosine")   # fake KDE at real points
    s_gr = T.compact_KDE(zr, zf, h_r, kernel="cosine")   # real KDE at fake points
    num_real, num_fake = np.sum(s_rr > c_r), np.sum(s_ff > c_f)
    topr = np.sum((s_rr > c_r) * (s_rg > c_f)) / num_real
    topp = np.sum((s_ff > c_f) * (s_gr > c_r)) / num_fake
    return dict(z_r=zr, z_f=zf, h_r=float(h_r), h_f=float(h_f),
                c_r=float(c_r), c_f=float(c_f), p_at_r=s_rr, q_at_f=s_ff,
                q_at_r=s_rg, p_at_f=s_gr, topp=float(topp), topr=float(topr))


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", default="ood-faces")
    ap.add_argument("--backbone", default="dinov2")
    ap.add_argument("--degradation", default="elastic")
    ap.add_argument("--cache-n", type=int, default=9500)
    ap.add_argument("--n", type=int, default=2000,
                    help="Subsample for the package comparison; the package is "
                         "O(n^2) in python (~50 s at 9500) and nothing compared "
                         "here depends on n.")
    ap.add_argument("--seeds", type=int, default=20,
                    help="Bootstrap seeds for the spread check.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    npz, _ = cache_paths(args.cache_dir, args.scenario, args.backbone,
                         args.cache_n, 0, args.degradation)
    with np.load(npz) as z:
        feats = {k: z[k] for k in z.files}
    f_ref_full, f_anom_full = feats["ref"], feats["anom"]
    from tailgen.degradation import get_family
    levels = sorted(float(d) for d in get_family(args.degradation).levels)

    # ---- 1. TopP&R against the package --------------------------------------
    print(f"\n1. TopP&R vs top_pr package  (n = {args.n}, delta = {levels[5]:g})",
          flush=True)
    n = args.n
    f_ref = f_ref_full[:n]
    deg = feats[dkey(levels[5])]
    for a in (0.0, 0.05, 0.1):
        na = int(round(a * n))
        f_fake = np.concatenate([deg[: n - na]] + ([f_anom_full[:na]] if na else []), 0)
        t = time.time()
        pkg = package_parts(f_ref, f_fake)
        t_pkg = time.time() - t
        br, bf = package_boot_weights(n, len(f_fake), device)
        t = time.time()
        mine = mine_full(f_ref, f_fake, device, boot_ref=br, boot_fake=bf)
        t_mine = time.time() - t
        # ... and again on the package's own float32 projection, so the KDE,
        # bandwidth and band arithmetic is compared without the float32-vs-float64
        # projection difference in the way.
        tight = mine_full(f_ref, f_fake, device, boot_ref=br, boot_fake=bf,
                          z=(pkg["z_r"], pkg["z_f"]))
        tag = f"alpha={a:g}"

        r_proj = max(rel(mine["z_r"].cpu().numpy(), pkg["z_r"]),
                     rel(mine["z_f"].cpu().numpy(), pkg["z_f"]))
        check(f"{tag} projected features agree to float32", r_proj < 1e-5,
              f"scale-relative {r_proj:.2e} (package projects in float32, "
              f"this module in float64)")
        # Two tolerances per pass. `tol` is for the bandwidth, which the package
        # gets from scipy's exact cdist, so with the same projected features it
        # matches bit for bit. `tol_k` is for the KDE and the band, which the
        # package gets from sklearn's `euclidean_distances` -- the float32
        # |x|^2 + |y|^2 - 2x.y expansion, good to ~1e-7 relative, which is the
        # floor on this comparison and has nothing to do with this module.
        for lbl, mm, tol, tol_k in (("float64 projection", mine, 1e-5, 1e-5),
                                    ("package projection", tight, 1e-11, 1e-6)):
            check(f"{tag} bandwidths h_X, h_Y [{lbl}]",
                  rel(mm["h_r"], pkg["h_r"]) < tol and rel(mm["h_f"], pkg["h_f"]) < tol,
                  f"rel {max(rel(mm['h_r'], pkg['h_r']), rel(mm['h_f'], pkg['h_f'])):.2e}"
                  f"  h_X {mm['h_r']:.9f} vs {pkg['h_r']:.9f}, "
                  f"h_Y {mm['h_f']:.9f} vs {pkg['h_f']:.9f}")
            # This module drops the (pi/4h)^d normaliser, which cancels in every
            # comparison the metric makes; reinstated here to compare KDE values.
            worst = max(rel(mm[key].cpu().numpy() * topp_r.kde_scale(h), pkg[key])
                        for key, h in (("p_at_r", mm["h_r"]), ("q_at_f", mm["h_f"]),
                                       ("q_at_r", mm["h_f"]), ("p_at_f", mm["h_r"])))
            check(f"{tag} KDE values x (pi/4h)^32 [{lbl}]", worst < tol_k,
                  f"worst scale-relative {worst:.2e}")
            r_c = max(rel(mm["c_r"] * topp_r.kde_scale(mm["h_r"]), pkg["c_r"]),
                      rel(mm["c_f"] * topp_r.kde_scale(mm["h_f"]), pkg["c_f"]))
            check(f"{tag} c_X, c_Y on the package's bootstrap stream [{lbl}]",
                  r_c < tol_k, f"rel {r_c:.2e}")
            check(f"{tag} TopP, TopR exact on that stream [{lbl}]",
                  abs(mm["topp"] - pkg["topp"]) < 1e-12
                  and abs(mm["topr"] - pkg["topr"]) < 1e-12,
                  f"TopP {mm['topp']:.8f} vs {pkg['topp']:.8f}, "
                  f"TopR {mm['topr']:.8f} vs {pkg['topr']:.8f} "
                  f"({t_mine:.1f}s vs {t_pkg:.1f}s)")

        # The production sweep draws its own resamples: how much does that move?
        tp, tr = [], []
        for s in range(args.seeds):
            br2 = topp_r.boot_weights(n, 1000 + s, device)
            bf2 = topp_r.boot_weights(len(f_fake), 5000 + s, device)
            m2 = mine_full(f_ref, f_fake, device, boot_ref=br2, boot_fake=bf2)
            tp.append(m2["topp"]), tr.append(m2["topr"])
        tp, tr = np.array(tp), np.array(tr)
        okp = abs(tp.mean() - pkg["topp"]) <= 3 * max(tp.std(ddof=1), 1e-12)
        okr = abs(tr.mean() - pkg["topr"]) <= 3 * max(tr.std(ddof=1), 1e-12)
        check(f"{tag} package value within 3 sd of {args.seeds} bootstrap seeds",
              okp and okr,
              f"TopP {tp.mean():.5f}+-{tp.std(ddof=1):.5f} (pkg {pkg['topp']:.5f}), "
              f"TopR {tr.mean():.5f}+-{tr.std(ddof=1):.5f} (pkg {pkg['topr']:.5f})")

    # ---- the registry path, at the sweep's real size ------------------------
    print(f"\n2. sanity limits at (alpha, delta) = (0, 0), n = {args.cache_n}",
          flush=True)
    N = args.cache_n
    f_ref = f_ref_full
    ref_radii = knn_radii(f_ref, 5, device)
    ref_stats = ReferenceStats(f_ref, device=device)
    scratch: dict = {}

    def cell(a: float, d: float) -> tuple[Ctx, dict]:
        na = int(round(a * N))
        pool = feats[dkey(d)]
        f_fake = np.concatenate([pool[: N - na]] + ([f_anom_full[:na]] if na else []), 0)
        ctx = Ctx(f_ref=f_ref, f_fake=f_fake, ref_radii=ref_radii, ref_stats=ref_stats,
                  k=5, device=device, alpha=a, delta=d, backbone=args.backbone,
                  scratch=scratch, f_deg=pool, f_anom_all=f_anom_full,
                  n_inliers=N - na, n_anomalies=na)
        out = {}
        for m in ("toppr", "apbr"):
            out.update(METRICS[m](ctx))
        return ctx, out

    t = time.time()
    _, z00 = cell(0.0, levels[0])
    print(f"   (first cell {time.time()-t:.1f}s, reference side included)", flush=True)
    for key, lo in (("topp", 0.9), ("topr", 0.9), ("ip_alpha", 0.95)):
        check(f"(0,0) {key} >= {lo}", z00[key] >= lo, f"{key} = {z00[key]:.4f}")
    # IR_beta is NOT ~1 at the origin, and should not be asserted to be: its
    # b-curve ends at R_1, which is Coverage, so the integral is capped well
    # below 1 even for a fresh draw from Pr. The checkable statements are that
    # R_1 IS Coverage and that the origin is still the best cell on the grid.
    from tailgen.metrics.prdc import compute_prdc
    cov = compute_prdc(f_ref, feats[dkey(levels[0])], 5, device,
                       real_radii=ref_radii)["coverage"]
    check("(0,0) R_1 == prdc coverage exactly", z00["r_b1"] == cov,
          f"R_1 {z00['r_b1']:.16g} vs coverage {cov:.16g}")
    # IR_beta is a CALIBRATION score: it penalises R_b > b exactly as hard as
    # R_b < b. At the origin the b-curve runs ABOVE the diagonal -- the generated
    # samples nearest c_g already cover more reference balls than their share --
    # so IR_beta is 0.77 there, and DEGRADING the generated set pushes the curve
    # down toward the diagonal and raises IR_beta. That is a property of the
    # statistic, not of this implementation, and it is why a fresh draw from Pr
    # is not the best cell on the grid. Asserted as the mechanism, so a future
    # change that breaks it is visible.
    _, zdeg = cell(0.0, levels[5])
    check("(0,0) IR_beta is limited by over-coverage, not under-coverage",
          z00["ir_beta"] < z00["r_b1"] and zdeg["ir_beta"] > z00["ir_beta"],
          f"IR_beta {z00['ir_beta']:.4f} at origin < ceiling R_1 "
          f"{z00['r_b1']:.4f}, and rises to {zdeg['ir_beta']:.4f} at "
          f"delta={levels[5]:g}: the b-curve starts above the diagonal")

    print("\n3. IP_alpha closed form, where its sign condition holds", flush=True)
    # The identity needs P_a <= a for every a. Near the origin the generated
    # inliers are a fresh draw from Pr and the curve sits ON the diagonal, so
    # the condition fails by ~1e-2 -- the caveat in README section 3.3, not a
    # defect. Where it fails the gap is not free either:
    #
    #   \int|P-a| = (1/2 - \int P) + 2 \int_{P>a}(P - a)
    #   => IP = 2\int P - 4\int_{P>a}(P - a) = closed_form - 4\int_{P>a}(P - a)
    #
    # so the gap is NEGATIVE and bounded by 4 * max(P_a - a). The check is that
    # implication: exact where the condition holds, bounded where it does not.
    # The 1e-3 slack covers the O(1/n) difference between the interpolated
    # quantile r_a used for P_a and the step CDF F_r used for the closed form.
    for a in (0.0, 0.05, 0.1):
        for d in (levels[1], levels[len(levels) // 2], levels[-1]):
            _, zz = cell(a, d)
            viol, gap = zz["ipa_sign_violation"], zz["ipa_closed_form_gap"]
            ok = (abs(gap) < 1e-3 if viol <= 1e-9
                  else -4.0 * viol - 1e-3 <= gap <= 1e-3)
            check(f"alpha={a:g} delta={d:g}: "
                  f"{'gap < 1e-3' if viol <= 1e-9 else '-4*violation <= gap <= 0'}",
                  ok, f"max(P_a - a) = {viol:.2e}, gap = {gap:+.2e} "
                      f"(bound {-4.0 * viol:+.2e}), IP = {zz['ip_alpha']:.5f}")

    print("\n4. cell ordering: the hallucinations are the last rows", flush=True)
    ctx, _ = cell(0.1, levels[5])
    na = ctx.n_anomalies
    check("f_fake tail == anomaly pool prefix",
          bool(np.array_equal(ctx.f_fake[-na:], f_anom_full[:na])), f"{na} rows")
    check("f_fake head == degradation pool prefix",
          bool(np.array_equal(ctx.f_fake[:-na], feats[dkey(levels[5])][: N - na])),
          f"{N - na} rows")

    t = time.time()
    _, _ = cell(0.05, levels[5])
    print(f"\nper-cell cost at n = {N}: {time.time()-t:.2f}s for both metrics", flush=True)

    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else str(len(FAILURES)) + ' FAILURE(S)'}")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
