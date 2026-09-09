"""A feature extractor whose weights were fitted on one scenario's own data.

The pretrained backbones answer "what does a general-purpose vision model make
of this image". This one answers "what does a model that has seen nothing but
this reference set make of it" -- which is the question the in-support anomalies
pose, since ``attribute-bald`` is not unusual to a model trained on the internet
and is unusual only relative to a pool of men with hair.

ONE EXTRACTOR CLASS, MANY PROCEDURES. A domain backbone is registered by a NAME
(``dae``, and whatever comes next) that selects a directory of checkpoints, one
per scenario. What is inside the checkpoint -- the architecture, the objective,
the recipe -- is the checkpoint's business, and this class reads it from there.
So a second pretraining procedure is a new trainer plus one line in
``DOMAIN_BACKBONES``; nothing downstream of the feature matrix changes.

THE SCENARIO IS PART OF THE IDENTITY. ``needs_scenario = True``, so
``cache_features.py`` passes the scenario in and gets the encoder trained on that
scenario's reference set. There is no such thing as "the dae features" absent a
scenario, and the class refuses to be constructed without one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from torchvision import transforms as T

from ..base import FeatureExtractor
from ..preprocess import domain_tensor_transform, domain_transform
from . import checkpoint as ckpt_io
from .arch import build_arch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
#: Where trained encoders live: ``<root>/<backbone tag>/<scenario>.pt``.
DEFAULT_CKPT_ROOT = os.environ.get("TAILGEN_CKPT", os.path.join(REPO, "checkpoints"))


@dataclass(frozen=True)
class DomainBackbone:
    """A registered pretraining procedure: a name, and how to describe it."""

    tag: str
    desc: str
    #: Architectures a checkpoint under this tag is allowed to declare. A guard
    #: against pointing a tag at a directory of the wrong thing.
    archs: tuple = ("conv_ae",)

    def __post_init__(self) -> None:
        # NO UNDERSCORE IN A TAG. The sweep writes its columns as
        # f"{backbone}_{metric}" and merge_backbone_grid.py folds a backbone's
        # columns in by scanning for the prefix f"{tag}_", so a tag containing
        # "_" is ambiguous with a shorter tag plus a metric: "dae_es_fd" cannot
        # be told from tag "dae" with a metric "es_fd", and merging "dae" would
        # silently adopt -- and then drop -- the other backbone's columns.
        # Hyphens are what the scenario names already use and are unambiguous.
        if "_" in self.tag:
            raise ValueError(
                f"domain backbone tag {self.tag!r} contains '_', which collides "
                f"with the f'{{tag}}_{{metric}}' column convention. Use '-' "
                f"instead: {self.tag.replace('_', '-')!r}")


DOMAIN_BACKBONES: dict[str, DomainBackbone] = {
    "dae": DomainBackbone(
        tag="dae",
        desc="convolutional autoencoder fitted on the scenario's reference set",
        archs=("conv_ae",),
    ),
    # THE RESOLUTION CONTROL, registered rather than improvised. The one
    # asymmetry between the domain transform and the pretrained ones is that it
    # runs at 128 where they run at 224 and 299, and a reviewer is entitled to
    # ask whether a steeper contour is domain-training or merely a different
    # input size. Training the SAME architecture and objective at 224 answers it
    # -- and because it is a separate tag it gets separate checkpoints, separate
    # caches and separate CSV columns, so the two can be read side by side
    # instead of one overwriting the other.
    #
    #   ./scripts/train_domain_encoders.sh   # TAG=dae224 EXTRA="--resolution 224"
    # THE SAME PROCEDURE, STOPPED AT THE RIGHT EPOCH. `dae` was trained on the
    # fixed 200-epoch budget with nothing held back, and its own checkpoints
    # record what that cost: reconstruction MSE on the generalisation slice
    # bottoms out at epoch 40--70 and then climbs 15--25% while the train MSE
    # keeps falling. So every `dae` number is measured on an encoder past the
    # point where it stopped generalising. This tag is the same architecture,
    # objective, transform and seed, selected on a held-out slice of the
    # REFERENCE set instead of at a fixed epoch.
    #
    # A separate tag rather than a retrain in place, for the usual reason: the
    # comparison IS the result, and overwriting `dae` would leave nothing to
    # compare against -- and would invalidate the caches already built from it.
    #
    #   TAG=dae-es EXTRA="--val-frac 0.05 --early-stop-patience 20" \
    #     ./scripts/train_domain_encoders.sh
    #   TAG=dae-es ./scripts/domain_2x2.sh
    "dae-es": DomainBackbone(
        tag="dae-es",
        desc="the dae architecture and objective, early-stopped on a held-out "
             "slice of the reference set instead of run to a fixed epoch budget",
        archs=("conv_ae",),
    ),
    "dae224": DomainBackbone(
        tag="dae224",
        desc="the dae architecture and objective at 224px -- the resolution control",
        archs=("conv_ae",),
    ),
}


def ckpt_path(tag: str, scenario: str, root: Optional[str] = None) -> str:
    return os.path.join(root or DEFAULT_CKPT_ROOT, tag, f"{scenario}.pt")


class DomainFE(FeatureExtractor):
    """Features from the bottleneck of a checkpoint trained on this scenario."""

    needs_scenario = True

    def __init__(self, tag: str = "dae", scenario: Optional[str] = None,
                 ckpt_dir: Optional[str] = None, device="cuda",
                 dtype=torch.float32, path: Optional[str] = None):
        super().__init__(device, dtype)
        if path is None:
            if scenario is None:
                raise ValueError(
                    f"{tag} is a domain-trained backbone: there is one encoder per "
                    f"scenario, so scenario= is required (or an explicit path=).")
            path = ckpt_path(tag, scenario, ckpt_dir)
        spec = DOMAIN_BACKBONES.get(tag)
        ck = ckpt_io.load(path)
        if spec is not None and ck["arch"] not in spec.archs:
            raise SystemExit(f"{path}: architecture {ck['arch']!r} is not one of "
                             f"{spec.archs} declared for backbone {tag!r}")
        got = ck["data"].get("scenario")
        if scenario is not None and got != scenario:
            raise SystemExit(f"{path}: checkpoint was trained on {got!r}, "
                             f"asked for {scenario!r}")

        self.name = tag
        self.scenario = got
        self.path = path
        self.arch = ck["arch"]
        self.net = build_arch(ck["arch"], **ck["arch_kwargs"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval().to(self.device, self.dtype)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.dim = int(self.net.latent_dim)

        # The transform comes from the checkpoint, not from the module default,
        # so an encoder is always embedded through the pipeline it was fitted
        # through -- see checkpoint.py.
        self.preprocess = ck["preprocess"]
        self.resolution = int(self.preprocess["resolution"])
        self.sha = ck["weights_sha256"]
        self.model_id = f"{tag}/{self.arch}/d{self.dim}@{self.sha[:12]}"
        #: Recorded verbatim in the cache meta.
        self.checkpoint_meta = {
            "path": os.path.relpath(path, REPO) if path.startswith(REPO) else path,
            "weights_sha256": self.sha, "arch": self.arch,
            "arch_kwargs": ck["arch_kwargs"], "preprocess": self.preprocess,
            "training": ck["training"], "data": ck["data"],
        }

    @property
    def transform(self) -> T.Compose:
        return domain_transform(self.resolution)

    @property
    def tensor_transform(self) -> T.Compose:
        return domain_tensor_transform(self.resolution)

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.net.encode(batch.to(self.device, self.dtype))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"DomainFE(name={self.name!r}, scenario={self.scenario!r}, "
                f"dim={self.dim}, sha={self.sha[:12]})")
