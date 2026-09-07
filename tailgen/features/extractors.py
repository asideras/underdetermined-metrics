"""Feature extractors: Inception-V3 (FID weights), CLIP, DINOv2 -- and, from
``tailgen.features.domain``, any encoder trained on a scenario's own
reference set. Registered here so every experiment reaches all of them
through one name -> extractor map."""

from __future__ import annotations

from functools import partial
from typing import Callable, Optional

import torch
import torch.nn as nn
from torchvision import transforms as T

from .base import FeatureExtractor
from .preprocess import (
    clip_tensor_transform,
    clip_transform,
    dinov2_tensor_transform,
    dinov2_transform,
    inception_tensor_transform,
    inception_transform,
)


class InceptionFE(FeatureExtractor):
    """2048-d pool3 features from the TF-ported Inception used by standard FID.

    Requires ``pytorch-fid``. torchvision's ``inception_v3`` has different
    weights and yields FID values that are *not* comparable to the literature,
    so it is only used as an explicit, flagged fallback.
    """

    name = "inception"
    dim = 2048

    def __init__(self, device="cuda", dtype=torch.float32, allow_torchvision_fallback: bool = False):
        super().__init__(device, dtype)
        try:
            from pytorch_fid.inception import InceptionV3

            block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
            # We resize to 299 ourselves; the net still maps [0,1] -> [-1,1].
            self.net = InceptionV3([block_idx], resize_input=False, normalize_input=True)
            self.variant = "pt_inception-2015-12-05"
        except ImportError as exc:
            if not allow_torchvision_fallback:
                raise ImportError(
                    "InceptionFE needs the standard FID weights: `pip install pytorch-fid`. "
                    "Pass allow_torchvision_fallback=True to use torchvision's Inception "
                    "instead -- note its FID values are NOT comparable to published numbers."
                ) from exc
            from torchvision.models import Inception_V3_Weights, inception_v3

            net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
            net.fc = nn.Identity()
            self.net = net
            self.variant = "torchvision-imagenet1k-v1 (NON-STANDARD)"
        self.net.eval().to(self.device, self.dtype)

    @property
    def transform(self) -> T.Compose:
        return inception_transform()

    @property
    def tensor_transform(self) -> T.Compose:
        return inception_tensor_transform()

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        batch = batch.to(self.device, self.dtype)
        out = self.net(batch)
        if isinstance(out, (list, tuple)):  # pytorch-fid returns a list of blocks
            out = out[0]
        return out.flatten(1)


class CLIPFE(FeatureExtractor):
    """Projected CLIP image embeddings (FD_CLIP of Kynkaanniemi et al., 2022)."""

    name = "clip"

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device="cuda",
        dtype=torch.float32,
        normalize: bool = False,
    ):
        super().__init__(device, dtype)
        from transformers import CLIPModel

        self.model_id = model_id
        self.normalize = normalize
        self.net = CLIPModel.from_pretrained(model_id, dtype=dtype).eval().to(self.device)
        self.dim = self.net.config.projection_dim
        self.resolution = self.net.config.vision_config.image_size

    @property
    def transform(self) -> T.Compose:
        return clip_transform(self.resolution)

    @property
    def tensor_transform(self) -> T.Compose:
        return clip_tensor_transform(self.resolution)

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        feats = self.net.get_image_features(pixel_values=batch.to(self.device, self.dtype))
        if self.normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats


class DINOv2FE(FeatureExtractor):
    """CLS-token features from DINOv2 (FD_DINOv2 of Stein et al., 2023)."""

    name = "dinov2"

    def __init__(
        self,
        model_id: str = "facebook/dinov2-large",
        device="cuda",
        dtype=torch.float32,
        resolution: int = 224,
    ):
        super().__init__(device, dtype)
        from transformers import AutoModel

        self.model_id = model_id
        self.resolution = resolution
        self.net = AutoModel.from_pretrained(model_id, dtype=dtype).eval().to(self.device)
        self.dim = self.net.config.hidden_size

    @property
    def transform(self) -> T.Compose:
        return dinov2_transform(self.resolution)

    @property
    def tensor_transform(self) -> T.Compose:
        return dinov2_tensor_transform(self.resolution)

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        out = self.net(pixel_values=batch.to(self.device, self.dtype))
        return out.last_hidden_state[:, 0]  # CLS token


# ---------------------------------------------------------------------------
# The registry. Pretrained backbones, then every registered domain-trained
# procedure -- one entry per procedure, NOT per scenario: the scenario is an
# argument, because the same procedure is run separately on each reference set.
# ---------------------------------------------------------------------------
from .domain import DOMAIN_BACKBONES, DomainFE  # noqa: E402  (needs FeatureExtractor)

EXTRACTORS: dict[str, Callable[..., FeatureExtractor]] = {
    "inception": InceptionFE, "clip": CLIPFE, "dinov2": DINOv2FE,
}
for _tag in DOMAIN_BACKBONES:
    EXTRACTORS[_tag] = partial(DomainFE, _tag)

#: The pretrained backbones, in the order the paper reports them. Kept apart
#: from EXTRACTORS so a script can default to "the three standard ones" while
#: still ACCEPTING a domain-trained name on the command line.
STANDARD_BACKBONES = ["clip", "inception", "dinov2"]


def list_extractors() -> list[str]:
    """Every registered backbone name -- the choices a --backbone flag accepts."""
    return list(EXTRACTORS)


def needs_scenario(name: str) -> bool:
    """Must this extractor be told which scenario it is being built for?

    True exactly for the domain-trained ones, whose weights are the scenario.
    Read by cache_features.py, so registering a new procedure needs no edit
    there.
    """
    return name in DOMAIN_BACKBONES


def get_extractor(name: str, **kwargs) -> FeatureExtractor:
    if name not in EXTRACTORS:
        raise KeyError(f"Unknown extractor {name!r}; available: {sorted(EXTRACTORS)}")
    return EXTRACTORS[name](**kwargs)
