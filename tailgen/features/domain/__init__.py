"""Feature extractors trained on a scenario's own reference set.

    experiments/train_domain_encoder.py   fits one encoder per scenario
    checkpoints/<tag>/<scenario>.pt       where it lands, with its identity
    DomainFE(tag, scenario)               loads it as an ordinary backbone

Registered into ``tailgen.features.extractors.EXTRACTORS`` under its tag, so
``cache_features.py --backbone dae`` needs nothing this package does not already
provide.
"""

from .arch import ARCHS, ConvAutoencoder, build_arch
from .extractor import (
    DEFAULT_CKPT_ROOT,
    DOMAIN_BACKBONES,
    DomainBackbone,
    DomainFE,
    ckpt_path,
)

__all__ = ["ARCHS", "ConvAutoencoder", "build_arch", "DomainFE", "DomainBackbone",
           "DOMAIN_BACKBONES", "ckpt_path", "DEFAULT_CKPT_ROOT"]
