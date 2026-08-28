"""Run a feature extractor over a dataset and cache the result."""

from __future__ import annotations

import hashlib
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.base import RawImageDataset
from ..data.sources import DEFAULT_ROOT
from .extractors import FeatureExtractor
from .preprocess import build_transform

FEATURE_CACHE = os.environ.get("TAILGEN_FEATURE_CACHE", os.path.join(DEFAULT_ROOT, "features"))


def _cache_key(dataset, extractor, canonical_size, canonical_mode, n, seed) -> str:
    ident = "|".join(
        str(x)
        for x in (
            dataset.name,
            dataset.split,
            type(extractor).__name__,
            getattr(extractor, "model_id", getattr(extractor, "variant", "")),
            extractor.dim,
            canonical_size,
            canonical_mode,
            n,
            seed,
        )
    )
    return hashlib.sha1(ident.encode()).hexdigest()[:16]


@torch.no_grad()
def extract_features(
    dataset: RawImageDataset,
    extractor: FeatureExtractor,
    canonical_size: Optional[int] = None,
    canonical_mode: str = "crop",
    *,
    batch_size: int = 64,
    num_workers: int = 8,
    max_samples: Optional[int] = None,
    seed: int = 0,
    cache: bool = True,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> np.ndarray:
    """Return an ``(N, D)`` float32 feature matrix.

    The dataset's ``transform`` is temporarily replaced by
    ``canonical resize -> extractor preprocessing``; it is restored on exit.
    ``max_samples`` draws a seeded random subset, so the same subset is reused
    across extractors and runs.
    """
    cache_dir = cache_dir or FEATURE_CACHE
    key = _cache_key(dataset, extractor, canonical_size, canonical_mode, max_samples, seed)
    path = os.path.join(cache_dir, f"{extractor.name}_{dataset.name.replace('/', '-')}_{key}.npy")
    if cache and os.path.exists(path):
        if verbose:
            print(f"[features] cache hit {path}")
        return np.load(path)

    view = dataset
    if max_samples is not None and max_samples < len(dataset):
        idx = np.random.default_rng(seed).choice(len(dataset), max_samples, replace=False)
        view = torch.utils.data.Subset(dataset, sorted(idx.tolist()))

    original = dataset.transform
    dataset.transform = build_transform(extractor.transform, canonical_size, canonical_mode)
    try:
        loader = DataLoader(
            view,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        chunks = []
        for i, batch in enumerate(loader):
            if isinstance(batch, (list, tuple)):  # defensive: (image, label) datasets
                batch = batch[0]
            chunks.append(extractor(batch).float().cpu().numpy())
            if verbose and i % 20 == 0:
                print(f"[features] {extractor.name}/{dataset.name}: batch {i}/{len(loader)}", flush=True)
    finally:
        dataset.transform = original

    feats = np.concatenate(chunks, axis=0).astype(np.float32)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, feats)
        if verbose:
            print(f"[features] wrote {feats.shape} -> {path}")
    return feats
