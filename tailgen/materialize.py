"""Load a dataset into one canonical uint8 tensor held in RAM.

The underdetermination sweep needs random access to a fixed pool of images many
times over (once per degradation level), and needs them as tensors so the
elastic warp can be applied. Decoding from parquet on every pass would dominate
the runtime, so each pool is decoded ONCE into a contiguous uint8 tensor.

uint8, not float: at 3x256x256 a pool of 10000 images is 2.0 GB as uint8 and
7.9 GB as float32, and the warp casts per chunk anyway.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data.base import RawImageDataset
from .features.preprocess import CanonicalResize


def _collate(batch):
    return torch.stack(batch, 0)


def materialize(
    dataset: RawImageDataset,
    canonical_size: int,
    n: int,
    *,
    canonical_mode: str = "crop",
    offset: int = 0,
    seed: int = 0,
    num_workers: int = 8,
    batch_size: int = 128,
    verbose: bool = True,
) -> torch.Tensor:
    """Return an ``(n, 3, S, S)`` uint8 tensor of canonicalised images.

    ``offset`` skips the first ``offset`` entries of the seeded permutation, so
    two calls with ``offset=0`` and ``offset=n`` yield DISJOINT pools drawn from
    one shuffle -- which is how the reference set and the inlier pool are kept
    independent without re-shuffling.
    """
    if offset + n > len(dataset):
        raise ValueError(
            f"{dataset.name}: need {offset + n} images (offset {offset} + n {n}) "
            f"but the split holds {len(dataset)}"
        )
    idx = np.random.default_rng(seed).permutation(len(dataset))[offset : offset + n]

    original = dataset.transform
    # uint8 CHW without the float conversion ToTensor would do
    dataset.transform = T_uint8(canonical_size, canonical_mode)
    try:
        loader = DataLoader(
            Subset(dataset, idx.tolist()),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        )
        out = torch.empty(n, 3, canonical_size, canonical_size, dtype=torch.uint8)
        i = 0
        for blk in loader:
            out[i : i + len(blk)] = blk
            i += len(blk)
            if verbose and (i // batch_size) % 20 == 0:
                print(f"[materialize] {dataset.name}: {i}/{n}", flush=True)
    finally:
        dataset.transform = original
    return out


class T_uint8:
    """canonicalise -> uint8 CHW tensor, with no float round trip."""

    def __init__(self, size: int, mode: str = "crop") -> None:
        self.canon = CanonicalResize(size, mode=mode)

    def __call__(self, img):
        img = self.canon(img)
        a = np.array(img, dtype=np.uint8)  # np.array (not asarray) -> writable, no torch warning
        if a.ndim == 2:
            a = a[:, :, None].repeat(3, axis=2)
        return torch.from_numpy(a).permute(2, 0, 1).contiguous()
