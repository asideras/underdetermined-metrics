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
    a small sigma, where truncation actually bites.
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


# =============================================================================
# DEGRADATION FAMILIES
# =============================================================================
#
# The elastic warp above is one model of "poor fidelity". A reviewer can
# reasonably ask whether the conclusions are an artifact of that choice, so
# three further families are registered here: additive Gaussian noise, Gaussian
# blur and JPEG compression. Every family keeps the SAME CONTRACT as the warp,
# because the whole pipeline downstream (cache -> grid -> ceilings) assumes it:
#
#   1. ONE SCALAR AXIS, ``delta``, with ``delta = 0`` the EXACT identity.
#   2. RESOLUTION-INDEPENDENT UNITS. A level means the same degradation at 218,
#      256 or 64 px, so one level list is comparable across scenarios. (This is
#      the point of `s_for_pct`: raw `s` is not portable, and neither is a raw
#      blur sigma in pixels.)
#   3. ONE COMMON RANDOM REALISATION, SCALED BY delta. The stochastic families
#      (elastic, noise) draw their field from a generator the caller re-seeds
#      identically at every level, so a step along delta changes the AMPLITUDE
#      of a fixed realisation and not the realisation itself. The drift ceiling
#      D is a secant between consecutive levels, so a per-level re-draw would
#      add the field's own variance to every difference it measures.
#   4. UNIFORM LEVEL SPACING, equal to ``Family.step``, which is the secant
#      step ``h`` the drift ceiling uses. A family whose levels are unevenly
#      spaced has no single h and cannot report D.
#   5. CONTENT PRESERVED, QUALITY LOST. Not enforceable in code -- it is what
#      `degradation_examples.py` writes the strips out for.
#
# UNITS, one per family, all chosen so that the number is a physical quantity
# rather than an implementation parameter:
#
#   elastic  delta = mean warp displacement, % of image width
#   noise    delta = per-channel noise sd, % of the 0-255 dynamic range
#   blur     delta = Gaussian blur sd, % of image width
#   jpeg     delta = quality points below 100, i.e. quality = 100 - delta
#
# The four axes are NOT in a common unit -- there is none -- so each family's
# level list is its own, and cross-family comparison goes through the mean PSNR
# recorded per level (`mean_psnr`), which is the one currency all four share.

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

from torchvision.io import decode_jpeg, encode_jpeg


# --- the three new primitives ------------------------------------------------

def noise_sd(pct: float) -> float:
    """Noise sd in ``[0, 1]`` units from a percentage of the dynamic range."""
    return pct / 100.0


def add_noise(
    x: torch.Tensor,
    pct: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """i.i.d. Gaussian noise on a float batch ``(n, c, H, W)`` in ``[0, 1]``.

    Per-channel and per-pixel, sd ``pct``% of the dynamic range. Clamped to
    ``[0, 1]``: the result is written back as uint8, so values outside the range
    are not representable, and clipping is what a real sensor does. Clipping
    pulls the realised sd slightly below the nominal one for pixels near 0 or 1,
    which is why the strips report the measured PSNR as well as the nominal
    ``delta``.
    """
    if pct <= 0:
        return x.clone()
    e = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return (x + noise_sd(pct) * e).clamp_(0.0, 1.0)


def blur_sigma(pct: float, res: int) -> float:
    """Blur sd in PIXELS from a percentage of the image width.

    Held as a fraction of the width for the same reason the warp holds its
    smoothing scale there: a fixed pixel sigma is a different KIND of operation
    at 64 px (half the face) and at 256 px (a soft edge).
    """
    return pct / 100.0 * res


def gaussian_blur(x: torch.Tensor, pct: float, res: Optional[int] = None) -> torch.Tensor:
    """Isotropic Gaussian blur of a float batch, deterministic (no generator).

    The kernel is truncated at 3 sigma and renormalised by torchvision, and the
    border is REFLECT-padded -- the standard convention, and harmless here
    because blur has no noise field whose variance the padding could inflate
    (contrast the warp, which crops a margin for exactly that reason).
    """
    if pct <= 0:
        return x.clone()
    sigma = blur_sigma(pct, res or x.shape[-1])
    k = 2 * int(math.ceil(3.0 * sigma)) + 1
    return TF.gaussian_blur(x, [k, k], [sigma, sigma])


def jpeg_quality(pct: float) -> int:
    """Encoder quality from the axis: ``delta`` points below 100."""
    return int(round(max(1.0, min(100.0, 100.0 - pct))))


def jpeg_roundtrip(x: torch.Tensor, pct: float) -> torch.Tensor:
    """Encode a uint8 batch ``(n, 3, H, W)`` as JPEG and decode it back.

    Quantisation is defined on 8-bit samples, so unlike the other three
    families this one operates on uint8 directly rather than on a float batch.

    libjpeg's chroma subsampling is 4:2:0 at EVERY quality (unlike PIL, which
    switches to 4:4:4 above quality 94). The only thing the axis varies is
    therefore the quantisation table scale, which keeps the family smooth: a
    subsampling switch partway along delta would put a step change into the
    drift ceiling at one level and nowhere else.
    """
    if pct <= 0:
        return x.clone()
    q = jpeg_quality(pct)
    return torch.stack(decode_jpeg(encode_jpeg(list(x), quality=q)), 0)


def mean_psnr(clean: torch.Tensor, deg: torch.Tensor) -> float:
    """Mean per-image PSNR in dB between two uint8 batches; ``inf`` if identical.

    The one quantity all four families share, so a noise level and a JPEG level
    can be put on a common scale when the native units cannot be.
    """
    a = clean.to(torch.float64)
    b = deg.to(torch.float64)
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return float((10.0 * torch.log10(255.0 ** 2 / mse.clamp_min(1e-12))).mean())


# --- the registry ------------------------------------------------------------

@dataclass(frozen=True)
class Family:
    """One degradation axis: its units, its default levels, and how to apply it.

    ``apply`` takes a uint8 CPU chunk and returns a uint8 CPU chunk, so a family
    is free to work in whatever domain it is defined in (float for the warp,
    8-bit for JPEG) without the caller knowing.
    """

    name: str
    title: str                     # human name, for figure titles
    unit: str                      # what one unit of delta IS
    unit_short: str                # the same, short enough for an axis label
    axis_suffix: str               # printed right after the number ("%", "")
    levels: Sequence[float]        # default axis, uniformly spaced
    step: float                    # the spacing == the secant h for D
    params: Callable[[float, int], Dict[str, float]]   # level, res -> internals
    param_label: Callable[[float, int], str]           # the same, for a title
    apply: Callable[..., torch.Tensor]
    stochastic: bool

    def axis_label(self, level: float) -> str:
        return f"$\\delta$ = {level:g}{self.axis_suffix}"


def _apply_elastic(blk, level, res, device, generator):
    f = blk.to(device, torch.float32).div_(255.0)
    w = elastic_warp(f, s_for_pct(level, res), sigma=default_sigma(res), generator=generator)
    return w.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).cpu()


def _apply_noise(blk, level, res, device, generator):
    f = blk.to(device, torch.float32).div_(255.0)
    y = add_noise(f, level, generator=generator)
    return y.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).cpu()


def _apply_blur(blk, level, res, device, generator):
    f = blk.to(device, torch.float32).div_(255.0)
    y = gaussian_blur(f, level, res)
    return y.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).cpu()


def _apply_jpeg(blk, level, res, device, generator):
    return jpeg_roundtrip(blk, level)   # CPU, uint8 in and out


FAMILIES: Dict[str, Family] = {
    "elastic": Family(
        name="elastic",
        title="elastic distortion",
        unit="mean displacement, % of image width",
        unit_short="% of image width",
        axis_suffix="%",
        # The paper's axis. 0.5 steps to 5%: at 256 px the top level moves a
        # pixel by 12.8 px on average and content still survives.
        levels=tuple(i / 2 for i in range(11)),
        step=0.5,
        params=lambda d, res: {"s_in": s_for_pct(d, res, default_sigma(res)),
                               "check_pct": displacement_pct(
                                   s_for_pct(d, res, default_sigma(res)), res,
                                   default_sigma(res))},
        param_label=lambda d, res: f"$s$ = {s_for_pct(d, res, default_sigma(res)):.1f}",
        apply=_apply_elastic,
        stochastic=True,
    ),
    "noise": Family(
        name="noise",
        title="additive Gaussian noise",
        unit="noise sd, % of the 0-255 dynamic range",
        unit_short="% of dynamic range",
        axis_suffix="%",
        # 0 to 5% of the range, i.e. sd up to 12.75/255.
        #
        # HOW THE TOP OF EVERY AXIS IS SET. The grid only says something if a
        # step along delta and a step along alpha are comparable moves: if one
        # axis swamps the other the iso-contours collapse onto one of the two
        # edges and the figure shows nothing. So each family's range is scaled
        # to the SAME FD swing the paper's elastic axis produces. Measured on
        # ood-faces at n=2000, the FD swing over the full delta range divided
        # by the swing over the full alpha range (0 -> 0.1) is
        #
        #     elastic 0-5%     CLIP 3.44   Inception 1.94   DINOv2 0.78
        #     noise   0-5%     CLIP 1.32   Inception 2.83   DINOv2 0.85
        #
        # (The n=2000 pilot is trustworthy for this: its elastic/CLIP ratio is
        # 3.44, exactly the n=9500 grid's.) Noise is strictly monotone in FD on
        # all three backbones out to 14%, so the range is a free choice and 5%
        # is the one that matches.
        levels=tuple(round(0.5 * i, 2) for i in range(11)),
        step=0.5,
        params=lambda d, res: {"sd_01": noise_sd(d), "sd_255": 255.0 * noise_sd(d)},
        param_label=lambda d, res: f"$\\sigma$ = {255.0 * noise_sd(d):.1f}/255",
        apply=_apply_noise,
        stochastic=True,
    ),
    "blur": Family(
        name="blur",
        title="Gaussian blur",
        unit="blur sd, % of image width",
        unit_short="% of image width",
        axis_suffix="%",
        # 0 to 0.4% of the width: 0 to 1.02 px at 256. FIVE TIMES WEAKER than
        # a PSNR-matched range would ask for, and deliberately so -- see the
        # noise entry for how the top of each axis is set. Measured ratios of
        # the delta swing to the alpha swing (ood-faces, n=2000):
        #
        #     blur 0-0.4%   CLIP 2.83   Inception 5.18   DINOv2 0.28
        #     blur 0-2.0%   CLIP 13.0   Inception 12.0   DINOv2 0.59
        #
        # No single range makes all three diagonal: Inception is ~20x more
        # sensitive to blur than DINOv2 is, and that spread is a property of
        # the feature spaces, not of the scaling. 0.4% minimises the geometric
        # distance to the elastic profile. A 1 px blur is perceptually mild
        # (30 dB PSNR) and already moves Inception's FD by 4x the whole
        # contamination axis -- which is a finding, not a scaling bug.
        #
        # The bottom of the axis is dead at any resolution: a sub-pixel sigma
        # rounds back to the same uint8 image, so delta <= 0.1% (sigma <= 0.26
        # px at 256) is the EXACT identity and FD does not move off its clean
        # value. Those two levels are kept rather than trimmed, because delta =
        # 0 has to stay the identity anchor; D is simply 0 across them. The
        # dead zone is an absolute-pixel effect, so it ends at a slightly
        # different delta for the 218 px scenarios.
        levels=tuple(round(0.05 * i, 2) for i in range(9)),
        step=0.05,
        params=lambda d, res: {"sigma_px": blur_sigma(d, res),
                               "kernel": 2 * int(math.ceil(3.0 * blur_sigma(d, res))) + 1
                               if d > 0 else 1},
        param_label=lambda d, res: f"$\\sigma$ = {blur_sigma(d, res):.2f} px",
        apply=_apply_blur,
        stochastic=False,
    ),
    "jpeg": Family(
        name="jpeg",
        title="JPEG compression",
        unit="quality points below 100, i.e. % of the quality scale "
             "(quality = 100 - delta)",
        unit_short="quality points below 100",
        # Printed with a % sign, like every other family's axis label, so the
        # four strips carry one format. It is honest here because the encoder
        # quality scale IS 0-100: delta = 80 is 80% of the way down it. The
        # contour plots keep unit_short, which names the unit outright.
        axis_suffix="%",
        # quality 100 (identity, not encoded) down to 20 in steps of 10. The
        # axis runs this far down because JPEG spends its bit budget on the low
        # frequencies: on faces at 256 px, quality 50 is still 32.9 dB PSNR,
        # where the warp's FIRST level is already 25.2 dB. Blocking is
        # unmistakable by quality 20 and the face is still the same face.
        # Ratios of the delta swing to the alpha swing (ood-faces, n=2000),
        # against the elastic 3.44 / 1.94 / 0.78:
        #
        #     jpeg 0-80 (q>=20)   CLIP 2.86   Inception 2.92   DINOv2 0.76
        #     jpeg 0-90 (q>=10)   CLIP 3.72   Inception 4.48   DINOv2 1.48
        levels=tuple(float(10 * i) for i in range(9)),
        step=10.0,
        params=lambda d, res: {"quality": jpeg_quality(d) if d > 0 else 100},
        param_label=lambda d, res: f"$q$ = {jpeg_quality(d) if d > 0 else 100}",
        apply=_apply_jpeg,
        stochastic=False,
    ),
}


def list_families() -> List[str]:
    return list(FAMILIES)


def get_family(name: str) -> Family:
    if name not in FAMILIES:
        raise KeyError(f"unknown degradation {name!r}; registered: {list_families()}")
    return FAMILIES[name]


def degrade(
    x: torch.Tensor,
    level: float,
    family: str = "elastic",
    res: Optional[int] = None,
    chunk: int = 256,
    device: str = "cuda",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply ``family`` at ``level`` to a uint8 ``(n, c, H, W)`` batch.

    The family-generic entry point; ``degrade_uint8`` is the elastic-only one
    the original sweep calls and is left untouched. ``level <= 0`` is the exact
    identity for every family.

    Chunked for the same reason as the warp -- the intermediates are float32 and
    run to tens of GB over a whole pool -- and every family here is i.i.d. per
    image, so the chunking does not change the result's distribution. Note that
    this makes the realisation depend on ``chunk`` for the stochastic families:
    one pool must be degraded with one chunk size throughout, which it is,
    because the level loop lives above this call.
    """
    fam = get_family(family)
    if level <= 0:
        return x.clone()
    res = res or int(x.shape[-1])
    out = torch.empty_like(x)
    for i in range(0, len(x), chunk):
        out[i : i + chunk] = fam.apply(x[i : i + chunk], level, res, device, generator)
    return out
