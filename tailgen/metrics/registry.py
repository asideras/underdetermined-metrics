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
    # cache itself rests on. See tail_ratio below.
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
# Tail ratio, TR_q.
#
#   s(y; Pr)  = || y - NN_k(y; Pr) ||_2          per-sample atypicality
#   CVaR_q(S) = mean of the largest ceil(q|S|) scores
#   TR_q      = CVaR_q({ s(g; Pr) : g in Pg }) / CVaR_q({ s(r; Pr) : r in Pr })
#
# One statistic, applied twice against the same Pr with the same k and q: once to
# the generated set, once to Pr itself. The reference set is its own calibration,
# so TR = 1 means the generator's worst samples are no more atypical than real
# data's own natural spread, and TR > 1 says by how much the catastrophic tail is
# heavier. Nothing is thresholded and no point is dropped -- CVaR measures how far
# out the tail sits, not how many points cross a cutoff.
#
# Pr scores itself with knn_radii, which takes kthvalue(k + 1) because a point is
# its own nearest neighbour at distance 0. Those are the radii PRDC already
# builds, so the denominator is free.
#
# A held-out third draw R_cal was measured as an alternative denominator and
# dropped. It is a marginally different estimand -- distance to M neighbours
# rather than M-1, and a fresh point in an empty region has none of the
# same-sub-mode companions an in-sample outlier was drawn alongside -- worth 0.98%
# in the tail at k=5 on scenario B (0.06% in the mean). But the denominator is ONE
# SCALAR shared by every cell, so the choice is a constant rescaling of the whole
# grid: measured ratio 1.0097958496, identical across all 121 cells to ten
# decimals, verticality unchanged at 0.7525707469. It bought a third of the pool
# budget and 20 MB of cache for a constant factor, and it capped n at a third of
# the source. Self-calibration is the simpler statistic and the same measurement.
#
# The denominator depends on Pr alone, fixed for the whole grid, so it is computed
# once and cached in ctx.scratch -- as are the numerator's per-sample scores, which
# depend only on the point and Pr and so survive the prefix slicing per alpha.
# ---------------------------------------------------------------------------

# Set from sweep.py's --tr-k / --tr-q. tr_k = None means "use the sweep's --k".
PARAMS: Dict[str, Any] = {"tr_k": None, "tr_q": 0.1}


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
    """Mean of the largest ``ceil(q * n)`` scores -- the expected shortfall."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return float("nan")
    m = max(1, int(np.ceil(q * s.size)))
    # argpartition is O(n) and enough: CVaR needs the top-m as a SET, not sorted.
    return float(np.partition(s, s.size - m)[s.size - m:].mean())


@register("tail_ratio")
def tail_ratio(ctx: Ctx) -> Dict[str, float]:
    k = PARAMS["tr_k"] or ctx.k
    q = PARAMS["tr_q"]
    sc = ctx.scratch

    # denominator: Pr scored against itself, fixed for the whole grid, and free
    # when k matches the sweep's --k because PRDC already built those radii.
    key_den = ("tr_den", k, q)
    if key_den not in sc:
        s_ref = ctx.ref_radii if k == ctx.k else knn_radii(ctx.f_ref, k, ctx.device)
        sc[key_den] = cvar(s_ref, q)
    den = sc[key_den]

    # numerator: s(y; Pr) depends on y and Pr alone, so the pool's scores are
    # computed once per delta and the anomaly pool's once for the whole grid,
    # then prefix-sliced exactly as the feature matrices are.
    if ctx.f_deg is not None:
        key_deg = ("tr_deg", k, ctx.delta)
        if key_deg not in sc:
            sc[key_deg] = knn_dist_to(ctx.f_deg, ctx.f_ref, k, ctx.device)
        parts = [sc[key_deg][: ctx.n_inliers]]
        if ctx.n_anomalies:
            key_an = ("tr_anom", k)
            if key_an not in sc:
                sc[key_an] = knn_dist_to(ctx.f_anom_all, ctx.f_ref, k, ctx.device)
            parts.append(sc[key_an][: ctx.n_anomalies])
        s_gen = np.concatenate(parts, 0)
    else:  # no prefix information -- score the cell's cloud directly
        s_gen = knn_dist_to(ctx.f_fake, ctx.f_ref, k, ctx.device)

    return {"tail_ratio": cvar(s_gen, q) / den if den else float("nan")}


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
           "knn_radii", "ReferenceStats", "compute_prdc"]
