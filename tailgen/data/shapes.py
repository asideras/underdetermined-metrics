"""Count-controlled synthetic shapes: scenario count-shapes.

Motivation
----------
Aithal et al. (NeurIPS 2024) explain hallucinated fingers as MODE
INTERPOLATION: a diffusion model smoothly interpolates between nearby modes of
its training distribution and emits samples outside its support. Count is the
cleanest instance of that failure, because it is DISCRETE -- a generator moving
through the gap between two observed counts must pass through a count that
appears in no training image.

This module builds that experiment directly. The normal pool holds images with
``{2, 4, 6}`` objects; the anomaly pool holds ``{3, 5}``, each sitting BETWEEN
two observed modes. Nothing else differs between the pools.

Why interleave rather than hold the count fixed
-----------------------------------------------
A design with normal = 3 and anomaly = 4..10 leaks: the anomalies simply have
MORE STUFF, so total coverage, edge density and occlusion all separate the
pools and a scorer can succeed without ever individuating an object -- the same
kind of shortcut that ``Chubby`` turns out to be in the CelebA holdout.
Interleaving removes it by construction. ``{2,4,6}`` and ``{3,5}`` have the
same mean count (4), so any statistic that is roughly linear in the count --
total ink above all -- has a MATCHED MEAN across the two pools.

The one thing that cannot be matched
------------------------------------
``total_ink = count x mean_object_area``. Holding the per-object size
distribution fixed makes ink grow with the count; holding total ink fixed makes
object size shrink with it. One of the two must vary, so it is made
UNINFORMATIVE rather than constant: object radii are drawn from a wide
distribution that does not depend on the count, which fixes the mean object
scale across pools and leaves ink with matched means and heavily overlapping
spreads. ``--size-jitter`` controls that width; ``experiments/tune_shapes.py``
picks it by driving the AUROC of both cues to chance.

The images are RENDERED ON DEMAND from ``(seed, index)``, so the dataset is a
deterministic function of its parameters, supports random access, and occupies
no disk. Two datasets sharing a seed but differing in ``counts`` are disjoint
by construction.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .base import RawImageDataset

SHAPES = ("circle", "square", "triangle")
PALETTE = (
    (220, 60, 60), (60, 140, 220), (70, 180, 90), (240, 190, 60),
    (160, 90, 200), (240, 140, 60), (60, 200, 200), (230, 230, 230),
)
BACKGROUND = (25, 25, 30)


def render_scene(
    count: int,
    rng: np.random.Generator,
    size: int = 256,
    base_frac: float = 0.035,
    size_jitter: float = 0.55,
    max_tries: int = 200,
) -> Image.Image:
    """One image holding exactly ``count`` non-overlapping objects.

    ``base_frac`` is the mean area of a SINGLE object as a fraction of the
    canvas; it does not depend on ``count``, which is what keeps the mean object
    scale from encoding the count. ``size_jitter`` is the log-normal width of
    the per-object area around it.
    """
    img = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(img)
    placed: list[tuple[float, float, float]] = []

    for _ in range(count):
        area = base_frac * size * size * np.exp(rng.normal(0.0, size_jitter))
        r = float(np.sqrt(area / np.pi))
        r = min(r, size * 0.22)  # never large enough to crowd out the count
        x = y = 0.0
        for _try in range(max_tries):
            x, y = rng.uniform(r, size - r), rng.uniform(r, size - r)
            if all((x - px) ** 2 + (y - py) ** 2 > (r + pr) ** 2 for px, py, pr in placed):
                break
        else:
            # too crowded to place disjointly at this radius: shrink and accept
            r *= 0.6
            x, y = rng.uniform(r, size - r), rng.uniform(r, size - r)
        placed.append((x, y, r))

        colour = PALETTE[rng.integers(len(PALETTE))]
        shape = SHAPES[rng.integers(len(SHAPES))]
        if shape == "circle":
            draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
        elif shape == "square":
            draw.rectangle([x - r * 0.9, y - r * 0.9, x + r * 0.9, y + r * 0.9], fill=colour)
        else:
            draw.polygon([(x, y - r), (x - r * 0.92, y + r * 0.7), (x + r * 0.92, y + r * 0.7)],
                         fill=colour)
    return img


class ShapesDataset(RawImageDataset):
    """A pool of rendered scenes whose object counts are drawn from ``counts``.

    Index ``i`` is rendered from a generator seeded by ``(seed, i)`` and is
    assigned count ``counts[i % len(counts)]``, so the pool is exactly balanced
    over the counts, reproducible, and randomly accessible without storage.
    """

    def __init__(
        self,
        counts: Sequence[int],
        n: int = 60000,
        *,
        split: str = "train",
        name: str | None = None,
        size: int = 256,
        seed: int = 0,
        base_frac: float = 0.035,
        size_jitter: float = 0.55,
        transform=None,
    ) -> None:
        counts = tuple(int(c) for c in counts)
        super().__init__(name=name or f"shapes-{'-'.join(map(str, counts))}",
                         split=split, transform=transform)
        if not counts:
            raise ValueError("counts must be non-empty")
        self.counts, self.n, self.size, self.seed = counts, int(n), int(size), int(seed)
        self.base_frac, self.size_jitter = base_frac, size_jitter

    def __len__(self) -> int:
        return self.n

    def count_at(self, index: int) -> int:
        return self.counts[int(index) % len(self.counts)]

    def _raw_image(self, index: int) -> Image.Image:
        rng = np.random.default_rng((self.seed, int(index)))
        return render_scene(self.count_at(index), rng, size=self.size,
                            base_frac=self.base_frac, size_jitter=self.size_jitter)
