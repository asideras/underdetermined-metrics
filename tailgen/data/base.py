"""Core abstractions for raw (un-preprocessed) image datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from PIL import Image
from torch.utils.data import Dataset


class RawImageDataset(Dataset):
    """Uniform wrapper exposing a sequence of PIL images.

    No resizing, cropping or normalisation is applied. A ``transform`` may be
    supplied by the caller, but it defaults to ``None`` so that what comes out
    is exactly what is stored on disk (converted to RGB).
    """

    def __init__(
        self,
        name: str,
        split: str,
        transform: Optional[Callable[[Image.Image], Any]] = None,
        convert_rgb: bool = True,
    ) -> None:
        self.name = name
        self.split = split
        self.transform = transform
        self.convert_rgb = convert_rgb

    # --- to be implemented by subclasses -------------------------------
    def _raw_image(self, index: int) -> Image.Image:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    # -------------------------------------------------------------------
    def __getitem__(self, index: int) -> Any:
        img = self._raw_image(index)
        if self.convert_rgb and img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r}, split={self.split!r}, n={len(self)})"


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one dataset entry in the registry."""

    key: str
    builder: Callable[..., RawImageDataset]
    source: str
    default_split: str = "train"
    native_size: Optional[tuple[int, int]] = None
    notes: str = ""


@dataclass(frozen=True)
class BenchmarkPair:
    """An inlier dataset together with the dataset used for OOD injection."""

    key: str
    inlier: str
    ood: str
    description: str = ""
    tags: Sequence[str] = field(default_factory=tuple)
