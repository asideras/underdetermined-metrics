"""Elastic-warp degradation, parameterised in resolution-independent units.

THE WARP.  For an image of side ``W`` we draw two i.i.d. white-noise fields,
smooth each with a Gaussian of width ``sigma`` (in pixels) and scale by ``s``:

    d_x = s * (G_sigma * eps_x),   d_y = s * (G_sigma * eps_y),   eps ~ N(0, 1)

``d`` is a displacement field in PIXELS. Each output pixel is then sampled from
the input at its own location plus ``d``, bilinearly, with border padding:

    y(u) = x(u + d(u))

``s = 0`` is the exact identity.

WHY RAW ``s`` IS NOT PORTABLE.  Blurring a unit-variance white-noise field with
a normalised kernel ``g`` gives a field of standard deviation ``||g||_2``. For a
2-D separable Gaussian, ``||g||_2 = ||g_1d||_2^2``, and for sigma >> 1 the
continuous limit is

    ||g||_2 = 1 / (2 * sigma * sqrt(pi))

so the per-axis displacement has standard deviation ``sigma_d = s * ||g||_2``.
The magnitude ``|d| = sqrt(d_x^2 + d_y^2)`` of two independent equal-scale
Gaussians is Rayleigh, whose mean is ``sigma_d * sqrt(pi/2)``. Hence

    E|d| = s * ||g||_2 * sqrt(pi/2)  ~=  s / (2 * sqrt(2) * sigma)   pixels

Expressed as a percentage of the image width, and holding the SHAPE of the
deformation fixed across resolutions by keeping sigma a constant fraction of the
image (``sigma = c * W``, with c = 4/28 from the 28px default):

    delta% = 100 * E|d| / W = 100 * s / (2 * sqrt(2) * c * W^2)

**Displacement scales as 1/W^2.**  Matching 28x28's ``s = 40`` at 256x256 needs
``s = 40 * (256/28)^2 ~= 3345``, not ``40 * (256/28) ~= 366``. A sweep that
scales ``s`` linearly with resolution is ~9x too weak at 256px and produces
flat, uninformative metric surfaces. This is why the degradation axis of every
experiment here is specified as ``delta%`` and converted per scenario.

Because ``d`` is strictly linear in ``s``, the conversion is exact and needs no
search: one closed-form evaluation of ``||g||_2`` determines the whole scale.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

# The 28px MNIST default sigma=4.0 expressed as a fraction of image width. Held
# constant across resolutions so the warp stays the same KIND of deformation
# (coarse, whole-shape) rather than becoming fine texture ripple at 256px.
SIGMA_FRACTION = 4.0 / 28.0


def default_sigma(res: int) -> float:
    """Warp smoothing scale in pixels for an image of side ``res``."""
    return SIGMA_FRACTION * res


def _kernel_size(sigma: float) -> int:
    """Odd kernel width, matching the convention used by the warp itself."""
    return 2 * int(2 * sigma) + 1


def gaussian_kernel_l2(sigma: float, kernel_size: Optional[int] = None) -> float:
    """``||g||_2`` for the exact discrete separable kernel torchvision builds.

    Uses the real, truncated, renormalised kernel rather than the continuous
    approximation ``1/(2*sigma*sqrt(pi))``, so the conversion stays exact for
    the small sigma of a 32x32 scenario where truncation actually bites.
    """
    k = kernel_size or _kernel_size(sigma)
    half = (k - 1) * 0.5
    x = torch.linspace(-half, half, steps=k, dtype=torch.float64)
    pdf = torch.exp(-0.5 * (x / sigma) ** 2)
    g1 = pdf / pdf.sum()
    return float((g1 ** 2).sum())  # ||g_2d||_2 = ||g_1d||_2^2 = sum(g1^2)


def displacement_pct(s: float, res: int, sigma: Optional[float] = None) -> float:
    """Mean warp displacement ``E|d|`` as a percentage of image width."""
    if s <= 0:
        return 0.0
    sigma = default_sigma(res) if sigma is None else sigma
    mean_abs_d = s * gaussian_kernel_l2(sigma) * math.sqrt(math.pi / 2.0)
    return 100.0 * mean_abs_d / res


def s_for_pct(pct: float, res: int, sigma: Optional[float] = None) -> float:
    """Inverse of :func:`displacement_pct`: the ``s`` giving ``pct``% displacement.

    Exact, because ``d`` is linear in ``s``.
    """
    if pct <= 0:
        return 0.0
    sigma = default_sigma(res) if sigma is None else sigma
    per_unit = displacement_pct(1.0, res, sigma)
    return pct / per_unit


def elastic_warp(
    x: torch.Tensor,
    s: float,
    sigma: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply the warp to a float batch ``(n, c, H, W)``. ``s = 0`` is the identity.

    Operates in whatever value range ``x`` uses (no clamping), so it is safe on
    ``[0, 1]`` tensors; the caller owns the range.
    """
    if s <= 0:
        return x.clone()
    n, c, H, W = x.shape
    sigma = default_sigma(W) if sigma is None else sigma
    k = _kernel_size(sigma)

    # Generate the noise field with a margin of one kernel half-width and crop
    # back after blurring. torchvision's gaussian_blur pads with REFLECT, which
    # correlates the field with its own mirror image and inflates the variance
    # near the border by ~24% at these sigmas -- i.e. the warp would be
    # measurably stronger at the edges than in the middle. That is a confound
    # here, because the backbones disagree about the border: DINOv2 centre-crops
    # it away while Inception keeps it, so identical `s` would mean different
    # effective degradation per feature space. Cropping the margin makes the
    # field stationary across the image and the closed form above exact.
    m = (k - 1) // 2
    noise = torch.randn(
        2 * n, 1, H + 2 * m, W + 2 * m, device=x.device, dtype=x.dtype, generator=generator
    )
    d = TF.gaussian_blur(noise, [k, k], [sigma, sigma])[..., m : m + H, m : m + W] * s
    dx, dy = d[:n, 0], d[n:, 0]

    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    grid = torch.stack([xs, ys], -1).unsqueeze(0).expand(n, -1, -1, -1)
    # pixel displacement -> normalised [-1, 1] grid units
    grid = grid + torch.stack([dx * (2.0 / W), dy * (2.0 / H)], -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def degrade_uint8(
    x: torch.Tensor,
    s: float,
    sigma: Optional[float] = None,
    chunk: int = 256,
    device: str = "cuda",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Warp a uint8 ``(n, c, H, W)`` batch, returning uint8.

    Chunked because the warp is allocation-heavy: per call it builds two
    ``(n,1,H,W)`` noise fields, blurs them with a kernel that is itself
    ``O(W)`` wide, and materialises an ``(n,H,W,2)`` sampling grid. At
    3x256x256 with n=10000 those intermediates alone run to tens of GB.
    The warp is i.i.d. per image, so chunking does not change the result's
    distribution.
    """
    if s <= 0:
        return x.clone()
    out = torch.empty_like(x)
    for i in range(0, len(x), chunk):
        blk = x[i : i + chunk].to(device, torch.float32).div_(255.0)
        w = elastic_warp(blk, s, sigma=sigma, generator=generator)
        out[i : i + chunk] = w.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).cpu()
    return out
