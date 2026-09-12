"""Dataset backend: HuggingFace hub datasets, with optional label filtering."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from PIL import Image

from .base import RawImageDataset

# Candidate column names holding the image, in order of preference.
_IMAGE_COLUMNS = ("image", "img", "jpg", "png", "picture", "file")

DEFAULT_ROOT = os.environ.get(
    "TAILGEN_DATA_ROOT", os.path.expanduser("~/.cache/tailgen/data")
)


def _find_image_column(features) -> str:
    from datasets import Image as HFImage

    for name, feat in features.items():
        if isinstance(feat, HFImage):
            return name
    for name in _IMAGE_COLUMNS:
        if name in features:
            return name
    raise ValueError(f"Could not locate an image column among {list(features)}")


def _select_by_attrs(ds, attr_filter: dict):
    """Keep the rows whose label columns all match ``attr_filter``.

    Used to carve two disjoint sub-populations out of ONE annotated source --
    e.g. CelebA males with hair as the normal pool and bald males as the
    anomaly pool. Both then share the source's capture conditions, alignment
    and native resolution exactly, so the only systematic difference between
    them is the held-out attribute rather than the dataset of origin.

    ``select`` preserves row order, so the surviving index sequence is a
    deterministic function of the source; ``materialize`` does the shuffling.
    """
    import numpy as np

    missing = [c for c in attr_filter if c not in ds.features]
    if missing:
        raise ValueError(
            f"attr_filter names columns absent from the dataset: {missing}; "
            f"available: {sorted(ds.features)}"
        )
    mask = np.ones(len(ds), dtype=bool)
    for col, want in attr_filter.items():
        # one column at a time: arrow reads just that column, not the images
        mask &= np.asarray(ds[col]) == want
    keep = np.flatnonzero(mask)
    if keep.size == 0:
        raise ValueError(f"attr_filter {attr_filter} selects no rows")
    return ds.select(keep.tolist())


class FolderImageDataset(RawImageDataset):
    """Every image file in one local directory, in sorted filename order.

    For data that exists only as a folder of files -- the hands128 splits, whose
    originals were deleted after preprocessing -- so there is no hub copy to wrap.
    Sorted order makes an index stable across runs and machines, and ``path``
    turns a ``dataset_index`` back into the file it came from.
    """

    EXTENSIONS = (".png", ".jpg", ".jpeg")

    def __init__(
        self,
        root: str,
        split: str = "train",
        *,
        name: Optional[str] = None,
        transform: Optional[Callable[[Image.Image], Any]] = None,
    ) -> None:
        super().__init__(name=name or os.path.basename(os.path.normpath(root)),
                         split=split, transform=transform)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"{root}: not a directory")
        self.root = root
        self.files = sorted(f for f in os.listdir(root) if f.lower().endswith(self.EXTENSIONS))
        if not self.files:
            raise FileNotFoundError(f"{root}: no image files")

    def __len__(self) -> int:
        return len(self.files)

    def path(self, index: int) -> str:
        return os.path.join(self.root, self.files[int(index)])

    def _raw_image(self, index: int) -> Image.Image:
        return Image.open(self.path(index))


class HFImageDataset(RawImageDataset):
    """Wraps a ``datasets.Dataset`` from the HuggingFace hub."""

    def __init__(
        self,
        repo_id: str,
        split: str = "train",
        *,
        name: Optional[str] = None,
        config: Optional[str] = None,
        transform: Optional[Callable[[Image.Image], Any]] = None,
        cache_dir: Optional[str] = None,
        image_column: Optional[str] = None,
        streaming: bool = False,
        attr_filter: Optional[dict] = None,
        **load_kwargs: Any,
    ) -> None:
        super().__init__(name=name or repo_id, split=split, transform=transform)
        from datasets import load_dataset

        if streaming:
            raise ValueError(
                "streaming=True is not supported: random access is required. "
                "Materialise the dataset locally instead."
            )
        self.repo_id = repo_id
        self.config = config
        self.ds = load_dataset(
            repo_id,
            config,
            split=split,
            cache_dir=cache_dir or os.path.join(DEFAULT_ROOT, "hf"),
            **load_kwargs,
        )
        self.image_column = image_column or _find_image_column(self.ds.features)
        self.attr_filter = dict(attr_filter or {})
        if self.attr_filter:
            self.ds = _select_by_attrs(self.ds, self.attr_filter)

    def __len__(self) -> int:
        return len(self.ds)

    def _raw_image(self, index: int) -> Image.Image:
        img = self.ds[int(index)][self.image_column]
        if not isinstance(img, Image.Image):  # e.g. raw bytes / path
            img = Image.open(img if isinstance(img, str) else img["path"])
        return img
