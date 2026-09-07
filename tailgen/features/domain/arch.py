"""Architectures a domain-trained feature extractor can be built from.

ONE REGISTRY, ONE CONTRACT. Every architecture here is an ``nn.Module`` that

  * exposes ``latent_dim``,
  * maps a preprocessed batch to features with ``encode(x) -> (B, latent_dim)``,
  * and defines ``forward(x)`` as whatever its pretraining objective consumes.

Adding a second pretraining procedure -- a VAE, a masked autoencoder, a SimCLR
encoder -- means adding a class here and a trainer under ``experiments/``; the
extractor, the cache, the sweep and the 2x2 need no change, because they only
ever call ``encode``. The architecture's NAME is stored in the checkpoint, so a
checkpoint knows how to rebuild itself and cannot be loaded into the wrong class.

WHY NO BATCHNORM. The entire cache design rests on embedding being per-sample
and stateless -- ``cache_features.py`` slices anomaly features by prefix and
asserts a slice of the features equals the features of the slice. BatchNorm in
eval mode does satisfy that, but it carries running statistics estimated on the
reference set as extra checkpoint state that silently changes the map if a
future trainer forgets ``.eval()``. GroupNorm has no such state: the map is a
function of the weights alone, in train and eval mode alike.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _norm(ch: int, groups: int = 8) -> nn.GroupNorm:
    return nn.GroupNorm(min(groups, ch), ch)


class ConvAutoencoder(nn.Module):
    """A plain convolutional autoencoder. Its bottleneck is the feature vector.

    Five stride-2 stages take the 128x128 input down to 4x4, a linear layer
    reads the bottleneck off the flattened map, and the decoder mirrors it to a
    tanh output -- matching the [-1, 1] the domain transform normalises to, so
    the reconstruction target is inside the range the output can reach.

    The bottleneck, not a decoder feature or an intermediate map, is the
    representation: it is the only place in the network where the objective
    forces the whole image through a fixed-width code, which is what makes it
    comparable in kind to a pretrained backbone's pooled embedding.
    """

    kind = "conv_ae"

    def __init__(self, latent_dim: int = 256, in_ch: int = 3, base: int = 32,
                 depth: int = 5, resolution: int = 128) -> None:
        super().__init__()
        if resolution % (2 ** depth):
            raise ValueError(f"resolution {resolution} is not divisible by 2^{depth}")
        self.latent_dim = latent_dim
        self.resolution = resolution
        self.depth = depth
        chs = [min(base * 2 ** i, 256) for i in range(depth)]
        self.grid = resolution // 2 ** depth
        self.top = chs[-1]

        enc, c = [], in_ch
        for ch in chs:
            enc += [nn.Conv2d(c, ch, 4, 2, 1), _norm(ch), nn.SiLU(inplace=True)]
            c = ch
        self.enc = nn.Sequential(*enc)
        self.to_latent = nn.Linear(self.top * self.grid ** 2, latent_dim)

        self.from_latent = nn.Linear(latent_dim, self.top * self.grid ** 2)
        dec, c = [], self.top
        for ch in reversed(chs[:-1]):
            dec += [nn.ConvTranspose2d(c, ch, 4, 2, 1), _norm(ch), nn.SiLU(inplace=True)]
            c = ch
        dec += [nn.ConvTranspose2d(c, c, 4, 2, 1), _norm(c), nn.SiLU(inplace=True),
                nn.Conv2d(c, in_ch, 3, 1, 1), nn.Tanh()]
        self.dec = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.enc(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(-1, self.top, self.grid, self.grid)
        return self.dec(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


ARCHS: dict[str, type[nn.Module]] = {ConvAutoencoder.kind: ConvAutoencoder}


def build_arch(kind: str, **kwargs) -> nn.Module:
    if kind not in ARCHS:
        raise KeyError(f"Unknown architecture {kind!r}; registered: {sorted(ARCHS)}")
    return ARCHS[kind](**kwargs)
