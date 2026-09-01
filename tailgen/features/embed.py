"""Features for a materialised uint8 pool, via a backbone's tensor transform."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def embed(images: torch.Tensor, fe, batch_size: int = 128,
          device: str = "cuda:0") -> np.ndarray:
    """Embed an ``(n, 3, S, S)`` uint8 tensor into ``(n, D)`` float32 features.

    The pool is converted to float in [0, 1] and passed through the backbone's
    OWN geometric preprocessing (``fe.tensor_transform``), which is the same
    path every experiment uses -- so features from the cache, the grid sweep and
    the separability study are directly comparable.
    """
    tf = fe.tensor_transform
    out = []
    for i in range(0, len(images), batch_size):
        blk = images[i : i + batch_size].to(device, torch.float32).div_(255.0)
        out.append(fe(tf(blk)).float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)
