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

# The domain-trained encoders have no "official" preprocessing to inherit -- they
# are fitted here -- so one is fixed for them, and it is fixed ONCE for every
# scenario. See domain_transform() for why each choice is what it is.
DOMAIN_RESOLUTION = 128
DOMAIN_MEAN = (0.5, 0.5, 0.5)
DOMAIN_STD = (0.5, 0.5, 0.5)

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


class ClampUnit:
    """Clamp a float tensor back into [0, 1]. Only the domain path needs it.

    Bicubic resampling overshoots: downsampling a [0,1] tensor with it returns
    values a little outside the range. For the pretrained backbones that is
    harmless -- their normalisation is affine and the network was never promised
    a bounded input. For an AUTOENCODER it is not: the tensor after this step is
    both the encoder's input and the reconstruction TARGET, so an unclamped
    overshoot is ringing that the decoder is asked to reproduce. Clamping first
    keeps the target inside the range the decoder's tanh can actually reach.

    A class rather than a lambda so the transform is picklable across dataloader
    workers and prints readably in a checkpoint's recorded pipeline.
    """

    def __call__(self, x):
        return x.clamp(0.0, 1.0)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "ClampUnit()"


def domain_transform(resolution: int = DOMAIN_RESOLUTION) -> T.Compose:
    """The preprocessing for a DOMAIN-TRAINED encoder. One map, every scenario.

    The pretrained backbones inherit their stage-2 transform from whoever
    trained them. A domain encoder is trained here, so the transform is a choice,
    and it is made once and shared by every scenario -- the encoder WEIGHTS are
    what adapts to a domain, never the pipeline in front of them. A per-scenario
    transform would put a scenario-dependent map inside the thing being compared
    across scenarios.

    ``Resize((R, R))``, NOT short-side-resize + centre crop. Stage 1 has already
    made the image square, and on a square image the crop that CLIP and DINOv2
    apply is a no-op -- so a square resize is *the same map* they perform, minus
    the machinery. Writing it as an explicit crop would be worse than redundant
    here: at the canonical sizes it is inert, but it would silently reintroduce
    exactly the centre crop that ``CANONICAL_MODES`` chose "stretch" to avoid on
    the attribute-* scenarios, where the top of the frame carries the held-out
    attribute.

    ``R = 128`` because the encoder is convolutional with a fixed input shape and
    ONE architecture must serve canonical sizes 218 and 256 alike. 128 halves
    cleanly five times down to a 4x4 feature map, and it sits within a factor of
    two of what the pretrained backbones see (224, 299), so the degradation
    reaches this encoder at a comparable amplitude: delta = 5% of width is 6.4 px
    here against 11.2 px at 224.

    Bicubic with antialias, matching CLIP and DINOv2. The antialias is not
    cosmetic: 256 -> 128 and 218 -> 128 are both downsamples, and an aliased one
    would stamp a resampling signature that differs between pools reaching the
    encoder from different native resolutions (AFHQ arrives via 512 -> 256, CelebA-HQ
    natively at 256).

    Normalisation by the FIXED constant 0.5/0.5 -- [0,1] -> [-1,1] -- and not by
    reference-set statistics. Reference statistics would make the transform
    scenario-dependent, which is the one thing this pipeline must not be, and
    would fold a fitted quantity into a stage that is supposed to be a constant.
    [-1,1] also matches the decoder's tanh output.
    """
    return T.Compose([
        T.Resize((resolution, resolution), interpolation=BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(DOMAIN_MEAN, DOMAIN_STD),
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


def domain_tensor_transform(resolution: int = DOMAIN_RESOLUTION) -> T.Compose:
    """Tensor-space twin of :func:`domain_transform`. See it for the choices.

    THIS IS THE PATH THAT MATTERS. The encoder is trained through this exact
    Compose and embedded through it again, so training and inference see one map
    rather than two implementations of one intention.
    """
    return T.Compose([
        T.Resize((resolution, resolution), interpolation=BICUBIC, antialias=True),
        ClampUnit(),
        T.Normalize(DOMAIN_MEAN, DOMAIN_STD),
    ])


TENSOR_TRANSFORMS = {
    "inception": inception_tensor_transform,
    "clip": clip_tensor_transform,
    "dinov2": dinov2_tensor_transform,
    "domain": domain_tensor_transform,
}
