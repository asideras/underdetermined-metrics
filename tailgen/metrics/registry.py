"""The metric registry: the six statistics this benchmark reports.

A metric is a function ``fn(ctx) -> dict[str, float]``. It is handed a
:class:`Ctx` holding the two feature clouds for one grid cell plus everything
derivable from the FIXED reference set, precomputed once for the whole grid.
Its keys become CSV columns named ``{backbone}_{key}``.

Registered here: ``fd`` (Frechet distance), ``mmd`` (CMMD's kernel two-sample
statistic) and ``prdc`` (precision, recall, density, coverage in one k-NN pass).
Adding one means writing the function, decorating it with ``@register``, and
giving it a label and an orientation in ``tailgen/experiments/plot_underdetermination.py``
(``PRETTY_M``, ``LOWER_IS_BETTER``, ``METRIC_ORDER``) so the figures pick it up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict

import numpy as np

from .frechet import ReferenceStats
from .mmd import MMDReference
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
    # free-form slot for whatever a metric wants to cache across cells; the
    # sweep creates it once and hands the same dict to every call. `mmd`
    # keeps its reference-side kernel mean here.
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
# The metrics themselves.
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


@register("mmd")
def mmd(ctx: Ctx) -> Dict[str, float]:
    """CMMD's kernel two-sample statistic -- see tailgen.metrics.mmd.

    The reference-side kernel mean depends on Pr alone, which the grid holds
    fixed, so it is built once and kept in ``ctx.scratch`` for the other 120
    cells -- the same amortisation ``ref_stats`` and ``ref_radii`` already get.
    """
    ref = ctx.scratch.get("mmd_ref")
    if ref is None:
        ref = ctx.scratch["mmd_ref"] = MMDReference(ctx.f_ref, device=ctx.device)
    return {"mmd": ref.mmd(ctx.f_fake)}


__all__ = ["Ctx", "METRICS", "register", "knn_radii", "ReferenceStats",
           "compute_prdc", "MMDReference"]
