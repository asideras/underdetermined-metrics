"""The metric registry: where a new method plugs in.

A metric is a function ``fn(ctx) -> dict[str, float]``. It is handed a
:class:`Ctx` holding the two feature clouds for one grid cell plus everything
derivable from the FIXED reference set, precomputed once for the whole grid.
Its keys become CSV columns named ``{backbone}_{key}`` -- the same schema the
real sweep writes, so ``experiments/plot_underdetermination.py`` picks up a new
metric with no change at all, as long as its name is added to ``LOWER_IS_BETTER``
there or it is fine with the default "lower = better" label.

To add a method, write a function and decorate it::

    @register("mymetric")
    def mymetric(ctx):
        return {"mymetric": some_score(ctx.f_ref, ctx.f_fake)}

then run ``python experiments/sweep_grid.py --metrics fd prdc mymetric``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict

import numpy as np

from .frechet import ReferenceStats
from .prdc import compute_prdc, knn_radii


@dataclass
class Ctx:
    """One grid cell, plus the reference-side quantities shared by every cell.

    ``ref_radii`` and ``ref_stats`` depend on Pr alone, which is fixed for the
    whole grid, so the sweep builds them once and passes them in -- an N x N
    distance matrix and a d x d matrix square root that cannot have changed.
    """

    f_ref: np.ndarray
    f_fake: np.ndarray
    ref_radii: np.ndarray
    ref_stats: ReferenceStats
    k: int
    device: str
    alpha: float
    delta: float
    backbone: str
    # The two matrices f_fake was cut from, unsliced, plus how many rows of each
    # this cell took. A per-sample statistic can therefore be computed ONCE per
    # delta over the whole pool and then prefix-sliced per alpha, turning an
    # 11 x 11 grid into 11 + 1 passes instead of 121 -- the same identity the
    # cache itself rests on. Only usable by a score that depends on the sample
    # and the FIXED Pr alone; a two-sample score like over_rep cannot use it.
    f_deg: np.ndarray = None          # the inlier pool at this delta, all n rows
    f_anom_all: np.ndarray = None     # the anomaly pool, all cached rows
    n_inliers: int = 0
    n_anomalies: int = 0
    # free-form slot for anything a new method wants to cache across cells;
    # the sweep creates it once and hands the same dict to every call.
    scratch: Dict[str, Any] = field(default_factory=dict)


METRICS: Dict[str, Callable[[Ctx], Dict[str, float]]] = {}


def register(name: str):
    def deco(fn):
        if name in METRICS:
            raise KeyError(f"metric {name!r} is already registered")
        METRICS[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------------------
# The five baselines. Identical calls to the ones in
# the grid sweep -- these exist so a metric can be
# diffed against the real one, and so a new method is always plotted next to
# what it has to beat.
# ---------------------------------------------------------------------------


@register("fd")
def fd(ctx: Ctx) -> Dict[str, float]:
    """Frechet distance against the cached reference Gaussian."""
    return {"fd": ctx.ref_stats.frechet_distance(ctx.f_fake)}


@register("prdc")
def prdc(ctx: Ctx) -> Dict[str, float]:
    """Precision, recall, density and coverage in one k-NN pass."""
    return compute_prdc(ctx.f_ref, ctx.f_fake, nearest_k=ctx.k, device=ctx.device,
                        real_radii=ctx.ref_radii)


# ---------------------------------------------------------------------------
# Local orthogonal projection -- null-space energy, NSE_q.
#
#   N_k(x) = the k nearest neighbours of x WITHIN X_ref
#   mu_x   = mean of N_k(x)
#   M_x    = [x_1 - mu_x, ..., x_k - mu_x]           (D x k)
#   U_r    = top-r left singular vectors of M_x      (D x r)
#   S(x)   = || (I - U_r U_r^T) (x - mu_x) ||_2^2
#
#   NSE_q  = mean of the largest ceil(q|X_gen|) values of S    <- the aggregator
#
# WHAT IT ASKS. The k reference neighbours span the directions in which real
# data actually varies AROUND THAT POINT. S(x) is the energy of x that lies
# outside that local span: a feature x has which its normal neighbours have no
# variance along at all. Distance to a locally FITTED r-flat rather than to the
# points themselves, so a sample sitting inside the reference manifold scores
# ~0 however far it is from any individual neighbour, and a sample displaced
# along a direction the neighbourhood is flat in scores high however close it is.
#
# ONE-SAMPLE, AND THAT BUYS THE CACHE BACK. S(x) depends on x and the FIXED Pr
# alone -- X_gen never enters. So the per-sample scores are computed ONCE per
# delta over the whole pool and prefix-sliced per alpha, the same identity the
# feature cache rests on: 11 + 1 passes for the grid instead of 121. The
# previous candidate was two-sample and could not do this.
#
# NOT SCALE-FREE. S is a squared length in feature space, so its magnitude
# depends on the backbone's embedding scale. Values are comparable across cells
# of one grid, NOT across backbones; every figure here normalises by the
# metric's own range, so that is handled, but a raw NSE printed next to another
# backbone's is meaningless.
#
# HOW IT IS COMPUTED. Never form U_r. With v = x - mu_x,
#
#   ||(I - U_r U_r^T) v||^2 = ||v||^2 - ||U_r^T v||^2
#
# and writing A = M_x^T (k x D, the centred neighbours as rows), the Gram matrix
# G = A A^T = M_x^T M_x is k x k -- not D x D -- with G = V L V^T giving the
# right singular vectors and L = diag(sigma^2). Since U_r = M_x V_r Sigma_r^-1,
#
#   ||U_r^T v||^2 = sum_{i<=r} (V[:,i] . A v)^2 / lambda_i
#
# so one k x k eigendecomposition per sample replaces a D x k SVD. At k=50,
# D=2048 that is a 50x50 symmetric eig instead of a 2048x50 SVD. Components with
# lambda_i at round-off are dropped rather than divided by: the centred
# neighbours span at most k-1 dimensions, so asking for r = k guarantees a null
# direction, and a near-null one inflates 1/lambda_i without bound.
# ---------------------------------------------------------------------------

# Set from sweep_grid.py's --score-k / --score-r / --score-q.
PARAMS: Dict[str, Any] = {"k": None, "r": 10, "q": 0.1}


def knn_dist_to(y: np.ndarray, x: np.ndarray, k: int, device: str,
                chunk: int = 2048) -> np.ndarray:
    """Distance from each row of ``y`` to its k-th nearest neighbour in ``x``.

    The cross-set counterpart of ``tailgen.metrics.prdc.knn_radii``, which takes
    ``kthvalue(k + 1)`` because a point is its own nearest neighbour at distance
    0. Here ``y`` and ``x`` are disjoint sets, so there is no self-distance to
    skip and the k-th value is ``kthvalue(k)``. Reduced blockwise: at n = 10000
    the full matrix is 400 MB and every cell would need one.
    """
    import torch

    d = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32), device=d)
    yt = torch.as_tensor(np.asarray(y, dtype=np.float32), device=d)
    if k > len(xt):
        raise ValueError(f"k={k} exceeds the reference set size {len(xt)}")
    out = torch.empty(len(yt), device=d)
    for i in range(0, len(yt), chunk):
        blk = torch.cdist(yt[i : i + chunk], xt)
        out[i : i + chunk] = blk.kthvalue(k, dim=1).values
    return out.cpu().numpy()


def cvar(scores: np.ndarray, q: float) -> float:
    """Mean of the largest ``ceil(q * n)`` scores -- sort, take the top q."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return float("nan")
    m = max(1, int(np.ceil(q * s.size)))
    # argpartition is O(n) and enough: the tail mean needs the top-m as a SET.
    return float(np.partition(s, s.size - m)[s.size - m:].mean())


def null_space_energy(f_gen: np.ndarray, f_ref: np.ndarray, k: int, r: int,
                      device: str, chunk: int = 256) -> np.ndarray:
    """S(x) for every row of ``f_gen``, against local r-flats fitted in ``f_ref``."""
    import torch

    if r >= k:
        raise ValueError(f"r={r} must be < k={k}: the centred neighbours span at "
                         f"most k-1 dimensions, so r = k is always rank deficient")
    d = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    X = torch.as_tensor(np.asarray(f_ref, dtype=np.float32), device=d)
    Y = torch.as_tensor(np.asarray(f_gen, dtype=np.float32), device=d)
    if k > len(X):
        raise ValueError(f"k={k} exceeds the reference set size {len(X)}")
    out = torch.empty(len(Y), device=d, dtype=torch.float64)

    for i in range(0, len(Y), chunk):
        j = min(i + chunk, len(Y))
        yb = Y[i:j]
        # Step 1. Neighbours are taken in the REFERENCE set only; the two sets
        # are disjoint draws, so there is no self-match to exclude.
        idx = torch.cdist(yb, X).topk(k, dim=1, largest=False).indices     # (B, k)
        # float64 from here: G squares the condition number of A, and a float32
        # eigendecomposition of it loses the small eigenvalues that the 1/lambda
        # term is most sensitive to.
        nb = X[idx].to(torch.float64)                                     # (B, k, D)
        mu = nb.mean(1)                                                   # (B, D)
        A = nb - mu.unsqueeze(1)                                          # (B, k, D)
        v = yb.to(torch.float64) - mu                                     # (B, D)

        G = A @ A.transpose(1, 2)                                         # (B, k, k)
        G = 0.5 * (G + G.transpose(1, 2))       # symmetrise away round-off
        lam, V = torch.linalg.eigh(G)           # ascending
        lam_r, V_r = lam[:, -r:], V[:, :, -r:]                            # top-r
        w = torch.bmm(A, v.unsqueeze(2))                                  # (B, k, 1)
        proj = torch.bmm(V_r.transpose(1, 2), w).squeeze(2)               # (B, r)
        # Drop numerically null directions instead of dividing by them.
        keep = lam_r > lam[:, -1:].clamp_min(0) * 1e-10
        energy = torch.where(keep, proj.pow(2) / lam_r.clamp_min(1e-300),
                             torch.zeros_like(proj)).sum(1)
        out[i:j] = v.pow(2).sum(1) - energy
    # The identity is exact in real arithmetic but subtractive, so a point lying
    # in the span can land a hair below zero.
    return out.clamp_min(0).cpu().numpy()


@register("null_energy")
def null_energy(ctx: Ctx) -> Dict[str, float]:
    """Tail mean of the local null-space energy."""
    k = PARAMS["k"] or ctx.k
    r, q = PARAMS["r"], PARAMS["q"]
    sc = ctx.scratch

    # One-sample: the score depends on the point and the FIXED Pr, so the pool's
    # scores are computed once per delta and the anomaly pool's once for the
    # whole grid, then prefix-sliced exactly as the feature matrices are.
    if ctx.f_deg is not None:
        key = ("nse_deg", k, r, ctx.delta)
        if key not in sc:
            sc[key] = null_space_energy(ctx.f_deg, ctx.f_ref, k, r, ctx.device)
        parts = [sc[key][: ctx.n_inliers]]
        if ctx.n_anomalies:
            ka = ("nse_anom", k, r)
            if ka not in sc:
                sc[ka] = null_space_energy(ctx.f_anom_all, ctx.f_ref, k, r, ctx.device)
            parts.append(sc[ka][: ctx.n_anomalies])
        s = np.concatenate(parts, 0)
    else:                      # no prefix information -- score the cloud directly
        s = null_space_energy(ctx.f_fake, ctx.f_ref, k, r, ctx.device)

    return {"null_energy": cvar(s, q)}


# ---------------------------------------------------------------------------
# YOUR NEXT METHOD GOES HERE.
#
# The goal the grid is built to test: iso-contours that run VERTICALLY, i.e. a
# score that moves with delta (fidelity) and is flat in alpha (contamination),
# so the number alone says which failure the practitioner has.
#
# Everything on ctx is already on the CPU as float32 numpy. If the method needs
# a fake-side k-NN radius, `knn_radii(ctx.f_fake, ctx.k, ctx.device)` is the
# same helper PRDC uses. Use ctx.scratch to hold anything expensive that depends
# only on f_ref -- it is shared across all cells of one run.
#
# @register("mymetric")
# def mymetric(ctx: Ctx) -> Dict[str, float]:
#     r = ctx.scratch.get("my_ref_thing")
#     if r is None:
#         r = ctx.scratch["my_ref_thing"] = expensive_on_ref(ctx.f_ref)
#     return {"mymetric": score(r, ctx.f_fake)}
# ---------------------------------------------------------------------------


__all__ = ["Ctx", "METRICS", "PARAMS", "register", "cvar", "knn_dist_to",
           "over_representation", "knn_radii", "ReferenceStats", "compute_prdc"]
