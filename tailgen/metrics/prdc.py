"""Improved Precision/Recall (Kynkaanniemi et al., 2019) and
Density/Coverage (Naeem et al., 2020).

All four share one construction: the k-NN radius of each sample defines a ball,
and the union of those balls is a nonparametric estimate of the manifold.

    precision = fraction of fake samples landing in the real manifold
    recall    = fraction of real samples landing in the fake manifold
    density   = average number of real balls a fake sample falls into, / k
    coverage  = fraction of real samples whose own ball contains some fake

Density and coverage were introduced because precision and recall are inflated
by real outliers: one outlier's large radius swallows arbitrarily many fakes.
Density is unbounded above (>1 means fakes concentrate in dense real regions);
coverage replaces the fake-side manifold with per-real-sample balls, so a
mode-collapsed generator cannot cover many real samples.

The distance matrices are never materialised in full: everything is reduced
blockwise on the GPU. At N = 10000 a single matrix is 400 MB, and a sweep needs
three of them per cell.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def _dev(device: str) -> torch.device:
    if device != "cpu" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def knn_radii(x: np.ndarray, nearest_k: int = 5, device: str = "cpu", chunk: int = 2048) -> np.ndarray:
    """Distance from each sample to its k-th nearest *other* sample.

    Self-distance is 0 and sorts first, so index ``k`` of the partition is the
    k-th nearest neighbour excluding the point itself.
    """
    d = _dev(device)
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32), device=d)
    out = torch.empty(len(xt), device=d)
    for i in range(0, len(xt), chunk):
        blk = torch.cdist(xt[i : i + chunk], xt)
        out[i : i + chunk] = blk.kthvalue(nearest_k + 1, dim=1).values
    return out.cpu().numpy()


def compute_prdc(
    real: np.ndarray,
    fake: np.ndarray,
    nearest_k: int = 5,
    device: str = "cpu",
    real_radii: Optional[np.ndarray] = None,
    fake_radii: Optional[np.ndarray] = None,
    chunk: int = 2048,
    return_per_sample: bool = False,
) -> Dict[str, float]:
    """Compute precision, recall, density and coverage.

    ``nearest_k`` is the manifold neighbourhood size: 5 is the Naeem et al.
    default used for density/coverage; the improved-P&R paper uses 3.

    ``real_radii`` may be passed in when the reference set is fixed across many
    calls (as in a sweep), which is the dominant cost otherwise.

    ``return_per_sample`` additionally returns, under the key ``per_sample``, the
    UNREDUCED vector behind each of the four numbers. All four are means -- that
    is the whole reason a rare defect is bounded in what it can do to them -- so
    the vector is what a bootstrap has to resample. Precision and density are
    per-FAKE-sample and recall and coverage are per-REAL-sample, which is also
    the reason the two pairs must be resampled separately: a confidence interval
    on precision is a statement about drawing another Pg, and one on recall is a
    statement about drawing another Pr.

    It costs one host transfer of four vectors and changes none of the returned
    means, so it is off by default only to keep a sweep's inner loop allocating
    nothing it will not read.
    """
    real = np.asarray(real, dtype=np.float32)
    fake = np.asarray(fake, dtype=np.float32)
    if real.shape[1] != fake.shape[1]:
        raise ValueError(f"feature dims differ: {real.shape[1]} vs {fake.shape[1]}")
    if min(len(real), len(fake)) <= nearest_k:
        raise ValueError(f"need more than nearest_k={nearest_k} samples in both sets")

    d = _dev(device)
    rr = knn_radii(real, nearest_k, device, chunk) if real_radii is None else real_radii
    fr = knn_radii(fake, nearest_k, device, chunk) if fake_radii is None else fake_radii
    rr_t = torch.as_tensor(np.asarray(rr, dtype=np.float32), device=d)
    fr_t = torch.as_tensor(np.asarray(fr, dtype=np.float32), device=d)

    rt = torch.as_tensor(real, device=d)
    ft = torch.as_tensor(fake, device=d)

    n_real, n_fake = len(rt), len(ft)
    fake_in_real_any = torch.zeros(n_fake, dtype=torch.bool, device=d)   # -> precision
    fake_in_real_cnt = torch.zeros(n_fake, dtype=torch.float64, device=d)  # -> density
    real_covered = torch.zeros(n_real, dtype=torch.bool, device=d)       # -> coverage
    real_in_fake_any = torch.zeros(n_real, dtype=torch.bool, device=d)   # -> recall

    for i in range(0, n_real, chunk):
        sl = slice(i, min(i + chunk, n_real))
        dist = torch.cdist(rt[sl], ft)                  # (b, n_fake)
        inside_real = dist <= rr_t[sl].unsqueeze(1)     # fake j inside real i's ball
        inside_fake = dist <= fr_t.unsqueeze(0)         # real i inside fake j's ball
        fake_in_real_any |= inside_real.any(dim=0)
        fake_in_real_cnt += inside_real.sum(dim=0).to(torch.float64)
        real_covered[sl] = inside_real.any(dim=1)
        real_in_fake_any[sl] = inside_fake.any(dim=1)

    out = {
        # float64 reductions: a float32 mean over 10k elements carries ~1e-7
        # relative error, which is enough to make a sweep's cells disagree at
        # the 6th decimal between runs on different hardware.
        "precision": float(fake_in_real_any.double().mean()),
        "recall": float(real_in_fake_any.double().mean()),
        "density": float(fake_in_real_cnt.mean() / float(nearest_k)),
        "coverage": float(real_covered.double().mean()),
    }
    if return_per_sample:
        # The four vectors these means reduce. Returned in the SAME dtypes the
        # reductions used, so `per_sample[k].mean()` reproduces `out[k]` exactly
        # rather than to within a float32 rounding -- asserted by the caller.
        out["per_sample"] = {
            "precision": fake_in_real_any.double().cpu().numpy(),
            "recall": real_in_fake_any.double().cpu().numpy(),
            "density": (fake_in_real_cnt / float(nearest_k)).cpu().numpy(),
            "coverage": real_covered.double().cpu().numpy(),
        }
    return out
