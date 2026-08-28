"""Frechet distance between two Gaussians fitted to feature sets.

FD(X, Y) = ||mu_x - mu_y||^2 + Tr(S_x + S_y - 2 (S_x S_y)^{1/2})

With Inception-V3 pool3 features this is exactly FID; with CLIP or DINOv2
features it is FD_CLIP / FD_DINOv2.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import linalg


def feature_statistics(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(mu, sigma)`` of an ``(N, D)`` feature matrix."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError(f"expected an (N, D) matrix, got shape {features.shape}")
    if features.shape[0] < 2:
        raise ValueError("need at least 2 samples to estimate a covariance")
    return features.mean(axis=0), np.cov(features, rowvar=False)


def frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError("the two feature sets have incompatible dimensions")

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    if not np.isfinite(covmean).all():
        # Singular product: nudge the diagonals and retry.
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"sqrtm produced a large imaginary component: {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real

    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def frechet_distance_from_features(real: np.ndarray, fake: np.ndarray, eps: float = 1e-6) -> float:
    """Convenience wrapper: fit both Gaussians and return the distance."""
    mu_r, sig_r = feature_statistics(real)
    mu_f, sig_f = feature_statistics(fake)
    return frechet_distance(mu_r, sig_r, mu_f, sig_f, eps=eps)


# ---------------------------------------------------------------------------
# GPU path with a cached reference.
#
# In a sweep the reference set Pr is FIXED across every cell, so mu_1, Sigma_1,
# Tr(Sigma_1) and Sigma_1^{1/2} are constants -- yet the SciPy path recomputes a
# dense sqrtm of (Sigma_1 Sigma_2) per cell, which is ~4 s at d = 2048 and the
# single largest per-cell cost.
#
# The trace term is rewritten via the similarity identity
#
#     Tr[(S1 S2)^{1/2}] = Tr[(S1^{1/2} S2 S1^{1/2})^{1/2}] = sum_i sqrt(lambda_i)
#
# where lambda are the eigenvalues of S1^{1/2} S2 S1^{1/2}. That matrix is
# symmetric PSD, so `eigvalsh` applies -- far cheaper and better conditioned
# than a general matrix square root, and it runs on the GPU. S1^{1/2} is
# computed once and reused for the whole grid.
# ---------------------------------------------------------------------------


class ReferenceStats:
    """mu, Sigma, Tr(Sigma) and Sigma^{1/2} of a fixed reference set."""

    def __init__(self, features: np.ndarray, device: str = "cuda", dtype=None) -> None:
        import torch

        ok = torch.cuda.is_available() or device == "cpu"
        self.device = torch.device(device if ok else "cpu")
        self.dtype = dtype or torch.float64
        x = torch.as_tensor(np.asarray(features), device=self.device, dtype=self.dtype)
        self.n, self.dim = x.shape
        self.mu = x.mean(0)
        xc = x - self.mu
        self.sigma = xc.T @ xc / (self.n - 1)
        self.trace = torch.trace(self.sigma)
        w, V = torch.linalg.eigh(self.sigma)
        self.sqrt_sigma = (V * w.clamp_min(0).sqrt()) @ V.T

    def frechet_distance(self, fake: np.ndarray) -> float:
        import torch

        y = torch.as_tensor(np.asarray(fake), device=self.device, dtype=self.dtype)
        mu2 = y.mean(0)
        yc = y - mu2
        sigma2 = yc.T @ yc / (len(y) - 1)
        diff = self.mu - mu2
        m = self.sqrt_sigma @ sigma2 @ self.sqrt_sigma
        m = (m + m.T) * 0.5  # symmetrise away round-off before eigvalsh
        lam = torch.linalg.eigvalsh(m).clamp_min(0)
        return float(diff @ diff + self.trace + torch.trace(sigma2) - 2.0 * lam.sqrt().sum())
