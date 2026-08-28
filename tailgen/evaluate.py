"""Evaluate two image sets across all three feature spaces."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from .data.base import RawImageDataset
from .data.registry import PAIRS, get_pair
from .features.extractors import get_extractor
from .features.pipeline import extract_features
from .features.preprocess import CANONICAL_SIZES
from .metrics import compute_prdc, frechet_distance_from_features

DEFAULT_EXTRACTORS = ("inception", "clip", "dinov2")


def compute_all_metrics(
    real: np.ndarray,
    fake: np.ndarray,
    nearest_k: int = 5,
    device: str = "cpu",
) -> Dict[str, float]:
    """Frechet distance plus precision/recall/density/coverage."""
    out = {"frechet_distance": frechet_distance_from_features(real, fake)}
    out.update(compute_prdc(real, fake, nearest_k=nearest_k, device=device))
    out["n_real"] = int(len(real))
    out["n_fake"] = int(len(fake))
    return out


def compare_datasets(
    real_ds: RawImageDataset,
    fake_ds: RawImageDataset,
    canonical_size: Optional[int],
    canonical_mode: str = "crop",
    extractors: Sequence[str] = DEFAULT_EXTRACTORS,
    *,
    n_samples: Optional[int] = 10_000,
    nearest_k: int = 5,
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = "cuda",
    seed: int = 0,
    extractor_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Metrics for one dataset pair in each requested feature space."""
    extractor_kwargs = extractor_kwargs or {}
    results: Dict[str, Dict[str, float]] = {}

    for name in extractors:
        fe = get_extractor(name, device=device, **extractor_kwargs.get(name, {}))
        common = dict(
            canonical_size=canonical_size,
            canonical_mode=canonical_mode,
            batch_size=batch_size,
            num_workers=num_workers,
            max_samples=n_samples,
            seed=seed,
            verbose=verbose,
        )
        real = extract_features(real_ds, fe, **common)
        fake = extract_features(fake_ds, fe, **common)
        results[name] = compute_all_metrics(real, fake, nearest_k=nearest_k, device=device)
        results[name]["feature_dim"] = int(real.shape[1])

        del fe
        import torch

        torch.cuda.empty_cache()

    return results


def evaluate_scenario(
    scenario: str,
    extractors: Sequence[str] = DEFAULT_EXTRACTORS,
    *,
    split: str = "train",
    ood_split: Optional[str] = None,
    canonical_size: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Dict[str, float]]:
    """Inlier-vs-OOD reference numbers for scenario ``A``, ``B`` or ``C``.

    These are the distances a *fully* OOD set produces -- the far end of the
    scale against which partially-contaminated sets are read.
    """
    inlier, ood = get_pair(scenario, split=split, ood_split=ood_split)
    size = canonical_size if canonical_size is not None else CANONICAL_SIZES.get(scenario)
    return compare_datasets(inlier, ood, canonical_size=size, extractors=extractors, **kwargs)


def format_results(results: Dict[str, Dict[str, float]]) -> str:
    """Render a results dict as a fixed-width table."""
    cols = ["frechet_distance", "precision", "recall", "density", "coverage"]
    head = f"{'feature space':<14}" + "".join(f"{c.replace('frechet_distance','FD'):>12}" for c in cols)
    lines = [head, "-" * len(head)]
    for name, row in results.items():
        lines.append(f"{name:<14}" + "".join(f"{row.get(c, float('nan')):>12.4f}" for c in cols))
    return "\n".join(lines)
