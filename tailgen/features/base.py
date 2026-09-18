"""The interface every feature extractor implements."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import transforms as T


class FeatureExtractor(nn.Module):
    """Common interface: ``transform`` for PIL input, ``forward`` for a batch."""

    name: str = "base"
    dim: int = 0
    def __init__(self, device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() or "cpu" in str(device) else "cpu")
        self.dtype = dtype

    @property
    def transform(self) -> T.Compose:
        """Preprocessing for a single PIL image."""
        raise NotImplementedError

    @property
    def tensor_transform(self) -> T.Compose:
        """Preprocessing for a batched float tensor in [0, 1]."""
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r}, dim={self.dim})"
