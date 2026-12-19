"""alpha-Precision and beta-Recall (Alaa et al., ICML 2022), integrated.

    P_a = (1/m) #{j : ||Y_j - c_r|| <= r_a},    r_a = a-quantile of {||X_i - c_r||}
    R_b = (1/n) #{i : Yt_i^b in B(X_i, NND_k(X_i))}
    IP  = 1 - 2 \\int_0^1 |P_a - a| da,   IR = 1 - 2 \\int_0^1 |R_b - b| db

where Yt_i^b is the generated sample nearest X_i among those inside the
generated b-support B(c_g, r^g_b). Both equal 1 when the curve sits on the
diagonal. Standard Precision and Recall are a = b = 1.

NAMING. The paper calls the two levels alpha and beta; this repo's alpha is the
hallucination fraction, so the level variables are ``a`` and ``b`` here, and the
grid axes keep their meaning. Nothing else is renamed.

THE EMBEDDING. The original method trains a one-class (Deep-SVDD-style)
hypersphere embedding on the real data before scoring. That is not done here:
Phi is the identity on top of whichever frozen extractor the rest of the sweep
is using, with c_r the mean of the reference features. A learned Phi is a new
feature extractor, and Prop. 2 already bounds what any scorer can see THROUGH a
given extractor, so swapping it in would change the experiment rather than add a
scorer to it. Distances and k match ``prdc.py`` exactly -- Euclidean on the raw
features, k = 5 -- so ``NND_k(X_i)`` is literally ``ctx.ref_radii``.

Authenticity, the third score in that paper, measures memorisation of training
samples. It is orthogonal to the contamination axis and is not computed.

WHY IP IS A MEAN OF A BOUNDED PER-SAMPLE SCORE. With F_r the empirical CDF of
the reference distances to c_r, 1{d <= r_a} = 1{F_r(d) <= a}, so integrating in
a gives \\int_0^1 P_a da = mean_j (1 - F_r(d_j)). Wherever the generated set is at
least as spread as the reference in every quantile (P_a <= a for all a, the case
for anything degraded or contaminated) the absolute value has a fixed sign and

    IP = 2 * mean_j (1 - F_r(||Y_j - c_r||)),

i.e. Eq. 1 with the per-sample score A(z) = 2(1 - F_r(||z - c_r||)) -- so Prop. 1
and the Prop. 2 ceiling apply to it verbatim. It is also the statistic FD's mean
term reads, squashed into [0, 1]: both score a sample by its distance to the
reference centroid, but a hallucination's contribution here saturates at the
floor instead of growing quadratically. The metric itself is always computed from
the integral, never the closed form, because the identity's sign condition fails
near (alpha, delta) = (0, 0) where the generated inliers are a fresh draw from Pr
and P_a ~ a. ``ipa_closed_form_gap`` logs the difference per cell.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

N_LEVELS = 100         # 101 grid points, a, b in {0, 0.01, ..., 1}


def reference_side(f_ref: np.ndarray, device) -> dict:
    """c_r, the sorted reference distances to it, and the r_a grid.

    Depends on Pr alone; built once per sweep like ``ref_radii`` and ``ref_stats``.
    """
    x = np.asarray(f_ref, dtype=np.float64)
    c = x.mean(0)
    d = np.sqrt(((x - c) ** 2).sum(1))
    d.sort()
    a_grid = np.linspace(0.0, 1.0, N_LEVELS + 1)
    return {"c_ref": c, "d_ref_sorted": d, "a_grid": a_grid,
            "r_a": np.quantile(d, a_grid),
            "c_ref_t": torch.as_tensor(c, device=device)}


def dist_to_centre(f: np.ndarray, ref: dict) -> np.ndarray:
    """||z - c_r|| for a pool of samples -- a per-sample score against a fixed Pr,
    so the sweep computes it once per degradation level and prefix-slices it."""
    x = np.asarray(f, dtype=np.float64)
    return np.sqrt(((x - ref["c_ref"]) ** 2).sum(1))


def alpha_precision(d_fake: np.ndarray, ref: dict) -> Dict[str, float]:
    """IP_alpha on the 101-level grid, plus P_0.95 and the closed-form gap."""
    a = ref["a_grid"]
    ds = np.sort(d_fake)
    # P_a = fraction of generated samples inside the reference a-support.
    p_a = np.searchsorted(ds, ref["r_a"], side="right") / len(ds)
    ip = 1.0 - 2.0 * float(np.trapz(np.abs(p_a - a), a))
    n = len(ref["d_ref_sorted"])
    f_r = np.searchsorted(ref["d_ref_sorted"], d_fake, side="right") / n
    closed = 2.0 * float(np.mean(1.0 - f_r))
    # The closed form needs P_a <= a for all a. It holds once the generated set
    # is genuinely more spread than the reference, and FAILS near the origin,
    # where the generated inliers are a fresh draw from Pr and the curve sits on
    # the diagonal from both sides. `ipa_sign_violation` is max(P_a - a), the
    # amount by which the condition is broken, so a nonzero gap can be read as
    # the caveat rather than as a bug.
    return {"ip_alpha": ip, "p_a95": float(p_a[95]),
            "ipa_closed_form_gap": ip - closed,
            "ipa_sign_violation": float(np.max(p_a - a))}


def beta_recall(f_ref: np.ndarray, f_fake: np.ndarray, ref_radii: np.ndarray,
                device, chunk: int = 2048) -> Dict[str, float]:
    """IR_beta on the 101-level grid, in one n x m pass.

    The generated samples are ordered by distance to c_g, so the b-support is a
    column PREFIX and the whole b-curve comes out of one pass: segment minima at
    the 101 cut points, then a running minimum across them gives, for every b at
    once, the distance from each reference sample to its nearest generated
    neighbour inside the b-support. Comparing that with ``ref_radii`` is the
    indicator R_b sums.
    """
    y = torch.as_tensor(np.asarray(f_fake, dtype=np.float32), device=device)
    x = torch.as_tensor(np.asarray(f_ref, dtype=np.float32), device=device)
    rad = torch.as_tensor(np.asarray(ref_radii, dtype=np.float32), device=device)
    m, n = len(y), len(x)
    cg = y.mean(0, keepdim=True)
    order = torch.argsort(((y - cg) ** 2).sum(1))
    y = y[order]

    # Pad to a whole number of equal segments so the 100 segment minima are one
    # reduction instead of 100. With m a multiple of 100 the cut points are
    # exactly ceil(b*m) for b = t/100; otherwise the last cuts land a little
    # short of the nominal level, so the actual b grid is what gets integrated.
    w = -(-m // N_LEVELS)
    pad = w * N_LEVELS - m
    cuts = np.minimum((np.arange(N_LEVELS + 1) * w), m)
    b_grid = cuts / m

    hits = torch.zeros(N_LEVELS + 1, dtype=torch.float64, device=device)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        d = torch.cdist(x[i0:i1], y)                               # (b, m)
        if pad:
            d = torch.cat([d, torch.full((i1 - i0, pad), float("inf"),
                                         device=device)], dim=1)
        seg = d.view(i1 - i0, N_LEVELS, w).amin(dim=2)             # (b, 100)
        pre = torch.cummin(seg, dim=1).values                      # prefix minima
        # b = 0 holds no generated samples at all, so R_0 = 0 by construction.
        pre = torch.cat([torch.full((i1 - i0, 1), float("inf"), device=device),
                         pre], dim=1)
        hits += (pre <= rad[i0:i1].unsqueeze(1)).double().sum(0)
    r_b = (hits / n).cpu().numpy()
    ir = 1.0 - 2.0 * float(np.trapz(np.abs(r_b - b_grid), b_grid))
    # R at b = 1 puts every generated sample in the support, which is exactly
    # Coverage (Naeem et al.) -- same balls, same k, same radii. Logged because
    # it is a free cross-check against the committed prdc column, and because it
    # is the ceiling on IR_beta: the b-curve cannot end above it, so IR_beta is
    # bounded well below 1 even for a perfect generator. test_extra asserts the
    # equality against compute_prdc.
    return {"ir_beta": ir, "r_b1": float(r_b[-1])}
