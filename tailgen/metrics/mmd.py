"""Maximum Mean Discrepancy with a Gaussian RBF kernel -- CMMD, generalised.

WHAT THIS IS

Jayasumana et al., "Rethinking FID: Towards a Better Evaluation Metric for Image
Generation" (CVPR 2024), propose replacing FID's Gaussian assumption with a
kernel two-sample statistic. Their CMMD is exactly:

    MMD^2(X, Y) = E k(x, x') + E k(y, y') - 2 E k(x, y),   k = RBF, sigma = 10

on L2-NORMALISED CLIP embeddings, scaled by 1000 for readability. The reference
implementation is https://github.com/sayakpaul/cmmd-pytorch; the constants and
the estimator below are that implementation's, verified against its source.

WHY IT EARNS A COLUMN NEXT TO FD

FD assumes both clouds are Gaussian and compares only their first two moments.
MMD with a characteristic kernel is zero if and only if the two distributions
are equal, so it is sensitive to structure FD is blind to by construction --
including, in principle, a small contaminated fraction that barely moves a mean
or a covariance. Whether it actually is, on this benchmark, is what the grid
measures; nothing here assumes the answer.

THREE SPACES, NOT ONE -- AND WHY THE FEATURES ARE NORMALISED

CMMD is defined on CLIP, but the kernel is not: any feature space admits it. We
report it in all three spaces the paper already uses, which makes one thing
mandatory. sigma = 10 is not a scale-free choice -- it is a distance in the
embedding space, calibrated for UNIT-NORM CLIP vectors, where ||x - y||^2 lies
in [0, 4]. Inception's pool3 features are unnormalised and have norms in the
tens; handed to the same kernel they would drive every exponent to zero, and the
statistic would read 0.000 for every pair of distributions on earth.

So every space is L2-normalised first. That keeps ONE bandwidth valid
everywhere, makes the three columns numerically comparable, and reproduces
CMMD's own pipeline in CLIP space (its embedder normalises too). The cost is
that norm information is discarded -- for a cosine-geometry space like CLIP or
DINOv2 that is where the signal lives anyway, and for Inception it is the price
of using the published bandwidth rather than inventing one.

NOTE ON NAMING. This is `mmd`, not `cmmd`. Our CLIP is ViT-B/32 (512-d
projected), the paper's is ViT-L/14-336, so the CLIP column is CMMD's estimator
but not its number; comparing to published CMMD values would be wrong.

BANDWIDTH ROBUSTNESS, measured rather than assumed. sigma = 10 is roughly 8x the
median pairwise distance between unit-normalised DINOv2 reference points (1.18),
so the kernel sits in a near-linear regime and the obvious objection is that any
result about MMD is really a result about too wide a bandwidth. Measured on
ood-faces/DINOv2, the ratio of MMD's response to contamination against its
response to degradation is 0.156 at sigma = 10, 0.150 at 2, 0.139 at the median
heuristic, 0.133 at 1, 0.082 at 0.5 and 0.044 at 0.25 -- stable over an order of
magnitude and WORSE for sharper kernels, against 1.275 for FD on the same cells.
The insensitivity is a property of the statistic here, not of the constant.

NUMERICS. The three kernel means are each close to 1 and the statistic is their
difference, order 1e-4 -- catastrophic cancellation territory. The pairwise sums
are therefore accumulated in float64 even though the distances are computed in
float32: at n = 9500 each mean is a sum of 90 million terms, where float32
accumulation alone would put the round-off within a factor of a thousand of the
signal.
"""

from __future__ import annotations

import numpy as np

#: The bandwidth of the RBF kernel, in units of embedding distance. cmmd-pytorch's
#: `_SIGMA`; valid because the features are unit-normalised below.
SIGMA = 10.0

#: cmmd-pytorch's `_SCALE`, "to make the metric more human readable". Kept so the
#: numbers are on the same scale as published CMMD values.
SCALE = 1000.0


def unit_normalize(x: np.ndarray) -> np.ndarray:
    """Rows to unit L2 norm. A zero row is left at zero rather than made NaN."""
    a = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-12)


def _kernel_mean(xt, yt, gamma: float, chunk: int, same: bool) -> float:
    """Mean of exp(-gamma ||xi - yj||^2) over ALL pairs, diagonal included.

    The biased ("minimum-variance") estimator of Gretton et al. eq. 5, which is
    what cmmd-pytorch uses and what its constants were chosen for. ``same`` is
    carried only for clarity at the call site: the diagonal is deliberately NOT
    excluded, so k(x, x) terms contribute exactly as they do upstream.
    """
    import torch

    n, m = len(xt), len(yt)
    x_sq = (xt * xt).sum(1)
    y_sq = (yt * yt).sum(1)
    total = 0.0
    for i in range(0, n, chunk):
        xb, xb_sq = xt[i : i + chunk], x_sq[i : i + chunk]
        # ||x - y||^2 expanded rather than cdist: one matmul, and the clamp
        # absorbs the small negatives the expansion produces for near-equal rows.
        d2 = (xb_sq[:, None] + y_sq[None, :] - 2.0 * (xb @ yt.T)).clamp_min_(0)
        total += float(torch.exp(d2.mul_(-gamma)).sum(dtype=torch.float64))
    return total / (n * m)


class MMDReference:
    """The reference side of the statistic, computed once for a fixed Pr.

    ``E k(x, x')`` depends on the reference set alone, which the (alpha, delta)
    grid holds fixed across all 121 cells, so it is computed once here -- the
    same contract :class:`tailgen.metrics.frechet.ReferenceStats` has for mu,
    Sigma and Sigma^{1/2}.
    """

    def __init__(self, features: np.ndarray, device: str = "cuda",
                 sigma: float = SIGMA, chunk: int = 2048) -> None:
        import torch

        ok = torch.cuda.is_available() or device == "cpu"
        self.device = torch.device(device if ok else "cpu")
        self.sigma = float(sigma)
        self.gamma = 1.0 / (2.0 * self.sigma ** 2)
        self.chunk = int(chunk)
        self.x = torch.as_tensor(unit_normalize(features), device=self.device)
        self.n, self.dim = self.x.shape
        self.k_xx = _kernel_mean(self.x, self.x, self.gamma, self.chunk, same=True)

    def mmd(self, fake: np.ndarray, scale: float = SCALE) -> float:
        """``scale * (E k(x,x') + E k(y,y') - 2 E k(x,y))`` against this reference."""
        import torch

        y = torch.as_tensor(unit_normalize(fake), device=self.device)
        k_yy = _kernel_mean(y, y, self.gamma, self.chunk, same=True)
        k_xy = _kernel_mean(self.x, y, self.gamma, self.chunk, same=False)
        return float(scale * (self.k_xx + k_yy - 2.0 * k_xy))


def mmd_from_features(real: np.ndarray, fake: np.ndarray, device: str = "cuda",
                      sigma: float = SIGMA, scale: float = SCALE,
                      chunk: int = 2048) -> float:
    """One-shot MMD between two feature matrices. Builds no reusable state."""
    return MMDReference(real, device=device, sigma=sigma, chunk=chunk).mmd(fake, scale)


__all__ = ["SIGMA", "SCALE", "MMDReference", "mmd_from_features", "unit_normalize"]
