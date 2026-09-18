"""Preprocessing pipelines for each feature extractor.

Two stages, deliberately separated:

1. **Canonicalisation** -- resize every image of a scenario to one common
   resolution *before* the extractor sees it. The datasets in a scenario have
   different native sizes (CelebA-HQ 256, AFHQ 512, ...); if the inlier and the
   OOD set reach the backbone through different amounts of resampling, the
   resampling artifact itself becomes discriminative and the metric measures
   interpolation rather than distribution shift.
2. **Extractor transform** -- the backbone's own official preprocessing.
"""

from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image
from torchvision import transforms as T

# Official normalisation constants.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

BICUBIC = T.InterpolationMode.BICUBIC
BILINEAR = T.InterpolationMode.BILINEAR


class CanonicalResize:
    """Bring an image to a square canonical resolution, preserving aspect ratio.

    Mode ``"crop"`` (default) resizes the short side to ``size`` and then takes
    a centre crop -- the standard LSUN recipe used by DDPM, ADM/guided-diffusion
    and StyleGAN. For an already-square image it is *exactly* a plain resize,
    because the crop is then a no-op; so this single rule is correct for square
    datasets (CelebA-HQ, AFHQ) and for variable-shape ones (LSUN) alike, and
    needs no per-scenario branching.

    Mode ``"stretch"`` resizes to ``size x size`` ignoring aspect ratio. It
    distorts non-square images and exists only for ablations; do not use it as
    a default. Anisotropic distortion applied to one dataset and not another
    correlates with the dataset label and becomes a shortcut cue.
    """

    def __init__(self, size: Optional[int], mode: str = "crop", interpolation=BICUBIC) -> None:
        if mode not in ("crop", "stretch"):
            raise ValueError(f"mode must be 'crop' or 'stretch', got {mode!r}")
        self.size = size
        self.mode = mode
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.size is None or img.size == (self.size, self.size):
            return img
        if self.mode == "stretch":
            return T.functional.resize(
                img, [self.size, self.size], interpolation=self.interpolation, antialias=True
            )
        img = T.functional.resize(
            img, self.size, interpolation=self.interpolation, antialias=True
        )
        return T.functional.center_crop(img, [self.size, self.size])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"CanonicalResize(size={self.size}, mode={self.mode!r})"


def inception_transform() -> T.Compose:
    """FID convention: stretch to 299x299, scale to [0,1].

    The [-1,1] shift is done inside the pytorch-fid network itself
    (``normalize_input=True``), so it is deliberately not applied here.
    """
    return T.Compose([
        T.Resize((299, 299), interpolation=BILINEAR, antialias=True),
        T.ToTensor(),
    ])


def clip_transform(resolution: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(resolution, interpolation=BICUBIC, antialias=True),
        T.CenterCrop(resolution),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def dinov2_transform(resolution: int = 224, resize_to: int = 256) -> T.Compose:
    return T.Compose([
        T.Resize(resize_to, interpolation=BICUBIC, antialias=True),
        T.CenterCrop(resolution),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_transform(
    extractor_transform: T.Compose,
    canonical_size: Optional[int],
    canonical_mode: str = "crop",
) -> T.Compose:
    """Prepend canonicalisation to an extractor's own transform."""
    return T.Compose([CanonicalResize(canonical_size, mode=canonical_mode), extractor_transform])


# Native inlier resolution per scenario -- the canonical size everything in that
# scenario (inlier, OOD, generated samples) is resized to.
#
# The attribute-* scenarios are CelebA's aligned 178x218 crops. 218 is the LONG side: canonicalising
# to it upsamples the width and leaves the height untouched, so nothing about
# the frame is thrown away -- see CANONICAL_MODES for why that matters here.
CANONICAL_SIZES: dict[str, int] = {
    "ood-faces": 256, "ood-scenes": 256, "attribute-bald": 218,
    "attribute-glasses": 218, "count-shapes": 256,
    # Stored at its canonical size already, so "crop" at native size is the identity.
    "hands": 128,
    # The ADM reproduction trains and samples at 64; its reference set is the same
    # folder downsampled once, so both sides of the comparison see one resample.
    "hands64": 64,
}


# Canonicalisation mode per scenario; anything unlisted uses "crop".
#
# The attribute-* scenarios are the exception to the "crop" default, and deliberately so. The centre
# crop of a 178x218 CelebA frame drops the top 11% of the height, which is the
# crown of the head -- precisely the region that separates the two pools, and
# also where the haired pool carries its hair volume. Cropping would weaken the
# held-out attribute on both sides for no reason other than the frame's aspect
# ratio.
#
# The docstring of CanonicalResize warns against "stretch" because an
# anisotropic distortion applied to one dataset and not another correlates with
# the dataset label and becomes a shortcut cue. That argument does not reach
# the attribute-* scenarios: both pools are rows of ONE source, every image is 178x218, so the
# stretch is a fixed class-independent map. It cannot carry label information.
CANONICAL_MODES: dict[str, str] = {"attribute-bald": "stretch",
                                   "attribute-glasses": "stretch"}


def canonical_mode_for(scenario: str, override: Optional[str] = None) -> str:
    """The canonicalisation mode for a scenario, unless the caller forces one."""
    return override or CANONICAL_MODES.get(scenario, "crop")


# ---------------------------------------------------------------------------
# Tensor-space equivalents of the transforms above.
#
# The underdetermination sweep degrades images with an elastic warp, which is a
# tensor operation. Round-tripping 10k warped tensors back through PIL for every
# degradation level just to re-apply a PIL transform is pure overhead, so the
# same three pipelines are provided for batched float tensors in [0, 1].
#
# These are the SAME operations with the same constants; they differ from the
# PIL path only in resampling implementation (torchvision resizes tensors,
# PIL resizes images), which shifts absolute FD slightly. A sweep therefore
# stays internally consistent -- every cell including the floor uses this path
# -- but its floor is not bit-comparable to a PIL-path dataset-level number.
# ---------------------------------------------------------------------------


def inception_tensor_transform() -> T.Compose:
    """FID convention on tensors: stretch to 299x299. Input and output in [0,1]."""
    return T.Compose([T.Resize((299, 299), interpolation=BILINEAR, antialias=True)])


def clip_tensor_transform(resolution: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(resolution, interpolation=BICUBIC, antialias=True),
        T.CenterCrop(resolution),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def dinov2_tensor_transform(resolution: int = 224, resize_to: int = 256) -> T.Compose:
    return T.Compose([
        T.Resize(resize_to, interpolation=BICUBIC, antialias=True),
        T.CenterCrop(resolution),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


TENSOR_TRANSFORMS = {
    "inception": inception_tensor_transform,
    "clip": clip_tensor_transform,
    "dinov2": dinov2_tensor_transform,
}
