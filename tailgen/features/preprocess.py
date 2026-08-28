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
    datasets (CelebA-HQ, AFHQ, CIFAR-10, SVHN) and for variable-shape ones
    (LSUN) alike, and needs no per-scenario branching.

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
CANONICAL_SIZES: dict[str, int] = {"A": 256, "B": 256, "C": 32}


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
