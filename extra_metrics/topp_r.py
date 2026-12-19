"""TopP&R (Kim et al., NeurIPS 2023), re-implemented on the GPU.

    TopP = #{j : q(Y_j) > c_Y  and  p(Y_j) > c_X} / #{j : q(Y_j) > c_Y}
    TopR = #{i : p(X_i) > c_X  and  q(X_i) > c_Y} / #{i : p(X_i) > c_X}

with p, q compact-support KDEs on the reference and generated sets and c_X, c_Y
bootstrap confidence bands. Every estimation choice is COPIED from the reference
package (``pip install top-pr``, ``top_pr/top_pr.py`` v0.2.1), including the ones
that look like accidents, because the point of the experiment is to measure the
published estimator rather than a tidied-up version of it:

  * random projection to 32 dims by a ``torch.nn.Linear`` whose weight is a
    xavier-normal draw under ``torch.manual_seed(99)`` -- so the matrix is a
    function of the input dimension alone, identical in every cell of every sweep;
  * the balloon bandwidth with k = 5 * 32 = 160, taken as the MEDIAN over rows of
    the k-th smallest distance to a HIGHER-INDEXED sample only (the package slices
    ``dist[i, i+1:]``, which makes h a function of sample ORDER -- see ``_balloon``);
  * the confidence band as the 0.9 quantile of 10 bootstrap sup-norms, evaluated
    at the sample points, which is where ``confband_est`` puts the grid for d > 3;
  * the cosine kernel, ``kernel="cosine"`` being the package default and the
    README's example.

Why a re-implementation at all: one package call on a 9500 x 9500 cell takes
~50 s (measured), and this sweep has ~6600 cells. ``tests/test_extra.py`` pins
this file against the package on real cells.

TWO THINGS ARE DONE DIFFERENTLY, AND NEITHER CHANGES A SCORE.

1. The kernel normaliser ``(pi / 4h)^d`` is dropped. It multiplies a KDE and its
   own confidence band by the same constant, and every comparison the metric makes
   pairs a score with a band computed at the SAME bandwidth, so it cancels in all
   four of them. Keeping it would mean carrying ``(pi/4h)^32``, which is ~1e-50,
   through float arithmetic for no reason. ``kde_scale`` reinstates it for the test.

2. The 10 bootstrap resamples are drawn ONCE per sweep and reused in every cell
   (common random numbers). The exchange rate is a finite difference between
   neighbouring cells, so an independent bootstrap per cell would inject its noise
   straight into the numerator of a slope. This is the same reasoning that gives
   the degradation axis one common displacement field scaled by delta.

Distances are computed in float64 via the ``|x|^2 + |y|^2 - 2x.y`` expansion. In
32 dims that is both fast and accurate enough to match scipy's exact ``cdist``
to ~1e-12; the float32 version of the same expansion, which is what
``torch.cdist`` uses by default at these sizes, is not.
"""

from __future__ import annotations

import os
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch

PROJ_DIM = 32          # TopP&R App. H.1
K_MULT = 5             # k = 5 * d_proj = 160, as in compute_top_pr
N_BOOT = 10            # App. H.2, Alg. 1
SIG_LEVEL = 0.1        # gamma; the package's `alpha`, App. H.3
BOOT_SEED_REF = 20231101
BOOT_SEED_FAKE = 20231102


# ---------------------------------------------------------------------------
# the random projection: byte-for-byte the package's construction
# ---------------------------------------------------------------------------

def projection_weight(d_in: int) -> np.ndarray:
    """The (32, d_in) matrix ``compute_top_pr`` projects with.

    ``Fix_seed(42)`` then ``torch.manual_seed(99)`` then ``xavier_normal_``: the
    Linear's own default init is overwritten, so the result depends on nothing but
    seed 99 and the shape. Reproduced by running the identical sequence rather
    than by reimplementing xavier, so that a change in torch's generator moves
    this file and the package together.
    """
    random.seed(42)
    np.random.seed(42)
    os.environ["PYTHONHASHSEED"] = str(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    proj = torch.nn.Linear(d_in, PROJ_DIM, bias=False).eval()
    torch.manual_seed(99)
    torch.nn.init.xavier_normal_(proj.weight)
    return proj.weight.detach().cpu().numpy().astype(np.float64)


def project(x: np.ndarray, w: np.ndarray, device) -> torch.Tensor:
    """x (n, d_in) -> (n, 32) float64 on ``device``; Linear is ``x @ W.T``."""
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device).double()
    wt = torch.as_tensor(w, device=device).double()
    return xt @ wt.T


# ---------------------------------------------------------------------------
# distances, bandwidth, KDE
# ---------------------------------------------------------------------------

def _cdist64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d2 = (a * a).sum(1, keepdim=True) + (b * b).sum(1) - 2.0 * (a @ b.T)
    return d2.clamp_min_(0.0).sqrt_()


def _balloon(z: torch.Tensor, chunk: int = 1024) -> float:
    """The package's balloon bandwidth, order dependence included.

    ``compute_top_pr`` builds it as::

        dist = cdist(data, data)[:-k]
        balloon[i] = sorted(dist[i, i+1:])[k-1]
        h = sorted(balloon)[int(len(balloon) * 0.5) - 1]

    so row i's k-th nearest neighbour is searched among the samples AFTER i only.
    That makes h a function of the row order: a late row has few candidates left
    and a correspondingly inflated distance. It is reproduced exactly here --
    the hallucinations are the last rows of the generated set, so the published
    estimator does see them in a particular way, and ``topp_h_fake`` is logged
    per cell to make whatever that does visible rather than hidden.
    """
    n = len(z)
    k = PROJ_DIM * K_MULT
    n_rows = n - k
    if n_rows <= 0:
        raise ValueError(f"need more than k={k} samples, got {n}")
    out = torch.empty(n_rows, dtype=torch.float64, device=z.device)
    cols = torch.arange(n, device=z.device)
    for i0 in range(0, n_rows, chunk):
        i1 = min(i0 + chunk, n_rows)
        d = _cdist64(z[i0:i1], z)
        rows = torch.arange(i0, i1, device=z.device).unsqueeze(1)
        d.masked_fill_(cols.unsqueeze(0) <= rows, float("inf"))
        out[i0:i1] = d.kthvalue(k, dim=1).values
    srt = out.sort().values
    return float(srt[int(n_rows * 0.5) - 1])


def kde_scale(h: float, d: int = PROJ_DIM) -> float:
    """``(pi / 4h)^d``, the constant this module leaves out. For the test only."""
    return float(np.exp(d * np.log(np.pi / (4.0 * h))))


def _kde(data: torch.Tensor, pos: torch.Tensor, h: float, chunk: int = 1024,
         weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Unnormalised compact cosine KDE of ``data`` at ``pos``.

        s(y) = (1/n) sum_i cos(pi/2 * ||y - X_i|| / h) * 1{||y - X_i|| <= h}

    ``weights`` (n, r) of bootstrap multiplicities gives the r resampled KDEs in
    the same pass, since a resample's kernel sum is a weighted sum of the same
    kernel matrix. Returns ``(s, s_weighted)``.
    """
    n = len(data)
    out = torch.empty(len(pos), dtype=torch.float64, device=pos.device)
    out_w = (torch.empty(len(pos), weights.shape[1], dtype=torch.float64,
                         device=pos.device) if weights is not None else None)
    c = np.pi / 2.0 / h
    for i0 in range(0, len(pos), chunk):
        i1 = min(i0 + chunk, len(pos))
        d = _cdist64(pos[i0:i1], data)
        kmat = torch.cos(d * c)
        kmat[d > h] = 0.0
        out[i0:i1] = kmat.sum(1) / n
        if weights is not None:
            out_w[i0:i1] = (kmat @ weights) / n
    return out, out_w


def boot_weights(n: int, seed: int, device, r: int = N_BOOT) -> torch.Tensor:
    """(n, r) multiplicities of r bootstrap resamples of {0..n-1}, fixed seed.

    Drawn once per sweep and handed to every cell: see the module docstring on
    common random numbers.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros((n, r), dtype=np.float64)
    for j in range(r):
        idx = rng.integers(0, n, size=n)
        w[:, j] = np.bincount(idx, minlength=n)
    return torch.as_tensor(w, device=device)


def confband(z: torch.Tensor, h: float, w: torch.Tensor, chunk: int = 1024,
             sig_level: float = SIG_LEVEL) -> Tuple[float, torch.Tensor]:
    """``(c, s)``: the band and the KDE of ``z`` at its own samples.

    ``confband_est`` takes sqrt(n) * sup|p - p*| per resample, the 1 - gamma
    quantile of those, then divides by sqrt(n). The factor cancels, so it is not
    carried. The sup is over the evaluation grid, which for d > 3 is the samples.
    """
    s, s_bs = _kde(z, z, h, chunk=chunk, weights=w)
    theta = (s.unsqueeze(1) - s_bs).abs().amax(dim=0).cpu().numpy()
    return float(np.quantile(theta, 1.0 - sig_level)), s


# ---------------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------------

def reference_side(f_ref: np.ndarray, device, chunk: int = 1024) -> dict:
    """h_X, p(X) and c_X. Depends on Pr alone, so the sweep builds it once."""
    w = projection_weight(f_ref.shape[1])
    z = project(f_ref, w, device)
    h = _balloon(z, chunk=chunk)
    boot = boot_weights(len(z), BOOT_SEED_REF, device)
    c, s = confband(z, h, boot, chunk=chunk)
    return {"proj_w": w, "z_ref": z, "h_ref": h, "c_ref": c, "p_at_ref": s,
            "supp_ref": s > c, "boot_fake": boot_weights(len(z), BOOT_SEED_FAKE, device),
            "chunk": chunk}


def top_pr_from_parts(ref: dict, z_fake: torch.Tensor,
                      p_at_fake: torch.Tensor, n_anom: int) -> Dict[str, float]:
    """TopP, TopR and the diagnostics for one cell.

    ``p_at_fake`` is the REFERENCE KDE evaluated at the generated samples, at
    h_X. It is a per-sample score against a fixed Pr, so the sweep computes it
    once per degradation level over the whole pool and prefix-slices it here --
    the identity the feature cache itself rests on. Everything else below depends
    on the generated set as a whole and is computed per cell.
    """
    chunk = ref["chunk"]
    h_f = _balloon(z_fake, chunk=chunk)
    boot = ref["boot_fake"]
    if len(z_fake) != boot.shape[0]:
        boot = boot_weights(len(z_fake), BOOT_SEED_FAKE, z_fake.device)
    c_f, q_at_fake = confband(z_fake, h_f, boot, chunk=chunk)
    q_at_ref, _ = _kde(z_fake, ref["z_ref"], h_f, chunk=chunk)

    supp_q = q_at_fake > c_f                      # significant generated samples
    supp_p = ref["supp_ref"]                      # significant reference samples
    num_fake = int(supp_q.sum())
    num_real = int(supp_p.sum())
    inter_p = int((supp_q & (p_at_fake > ref["c_ref"])).sum())
    inter_r = int((supp_p & (q_at_ref > c_f)).sum())

    kept = float("nan")
    if n_anom:
        # The hallucinations are the LAST n_anom rows of the generated set (the
        # sweep concatenates inliers then anomalies, and test_extra asserts it).
        # This is the mechanism: how many of them the support estimate keeps
        # before TopP scores anything.
        kept = float(supp_q[-n_anom:].double().mean())
    return {
        "topp": inter_p / num_fake if num_fake else float("nan"),
        "topr": inter_r / num_real if num_real else float("nan"),
        "topp_halluc_kept": kept,
        "topp_supp_q_frac": num_fake / len(z_fake),
        "topp_h_fake": h_f,
        "topp_c_fake": c_f,
    }
