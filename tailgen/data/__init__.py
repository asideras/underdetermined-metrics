from .base import BenchmarkPair, DatasetSpec, RawImageDataset
from .registry import (
    DATASETS,
    PAIRS,
    get_dataset,
    get_pair,
    list_datasets,
    list_pairs,
)
from .shapes import ShapesDataset
from .sources import HFImageDataset

__all__ = [
    "BenchmarkPair",
    "DatasetSpec",
    "RawImageDataset",
    "HFImageDataset",
    "ShapesDataset",
    "DATASETS",
    "PAIRS",
    "get_dataset",
    "get_pair",
    "list_datasets",
    "list_pairs",
]
