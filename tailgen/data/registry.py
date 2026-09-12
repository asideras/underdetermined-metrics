"""Registry of the datasets used in the paper and their inlier/OOD pairings."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from .base import BenchmarkPair, DatasetSpec, RawImageDataset
from .shapes import ShapesDataset
from .sources import FolderImageDataset, HFImageDataset

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_HANDS = os.path.join(_REPO, "data", "hands128")

# --------------------------------------------------------------------------
# Split aliasing: hub repos are inconsistent about how they name their splits.
# --------------------------------------------------------------------------
_SPLIT_ALIASES = {
    "train": ("train",),
    "val": ("validation", "valid", "val", "test", "train"),
    "validation": ("validation", "valid", "val", "test", "train"),
    "test": ("test", "validation", "valid", "val", "train"),
}


def _resolve_hf_split(repo_id: str, split: str, config: Optional[str] = None) -> str:
    """Map a requested split onto one that actually exists in the repo.

    ``"all"`` resolves to every split the repo has, joined with ``+`` -- the
    concatenation syntax ``datasets`` understands. CelebA's official splits are
    by IDENTITY, so this adds new people rather than near-duplicates of the
    training ones, which is why it is worth using here: it is the difference
    between n=7563 and n=9505 for the attribute scenarios.
    """
    from datasets import get_dataset_split_names

    try:
        available = set(get_dataset_split_names(repo_id, config))
    except Exception:  # offline, or gated -- let load_dataset raise instead
        return "train" if split == "all" else split
    if split == "all":
        order = [s for s in ("train", "validation", "valid", "val", "test") if s in available]
        return "+".join(order or sorted(available))
    if split in available:
        return split
    for candidate in _SPLIT_ALIASES.get(split, ()):
        if candidate in available:
            return candidate
    raise ValueError(
        f"{repo_id}: split {split!r} unavailable; choose from {sorted(available)}"
    )


def _hf(repo_id: str, config: Optional[str] = None, force_split: Optional[str] = None,
        **fixed: Any):
    """``force_split`` pins a dataset to its own split regardless of the caller.

    The attribute scenarios need every image CelebA has to reach a usable n, and
    that is a property of those pools rather than of whatever split a script
    happens to ask for -- so they pin it rather than depending on a CLI default.
    """
    def build(split: str = "train", **kwargs: Any) -> RawImageDataset:
        return HFImageDataset(
            repo_id,
            split=_resolve_hf_split(repo_id, force_split or split, config),
            config=config,
            **{**fixed, **kwargs},
        )

    return build


# CelebA attribute labels are +/-1. Scenario attribute-bald splits ONE annotated source into
# a normal pool and an anomaly pool by holding out a single attribute, so both
# pools inherit the same capture conditions, alignment and native resolution --
# the only systematic difference between them is the attribute itself.
#
#   normal : a man with hair. Free to vary in every other attribute (hair
#            colour, glasses, beard, pose, expression, background), which is
#            what a generator trained on this pool could legitimately recombine.
#   anomaly: a bald man. Not a novel COMBINATION of observed attributes but the
#            REMOVAL of one present in every training image, which is the
#            failure this scenario stands in for.
#
# ``Wearing_Hat`` is excluded from both: a hat hides the scalp, so a hatted
# image carries no evidence either way and would be label noise on the very
# axis the scenario is built on. ``Receding_Hairline`` is excluded from the
# normal pool so that baldness is a held-out endpoint rather than the extreme
# of an axis the pool already spans.
#
# ``Young`` is held at -1 in BOTH pools, which MATCHES AGE OUT. Bald men in
# CelebA are much older than haired ones -- unrestricted, ``Young`` holds for
# 24% of the anomaly pool against 71% of the normal pool, and ``Gray_Hair`` for
# 25% against 6% -- so without this the injected pool would carry an age shift
# alongside the missing attribute and a scorer could respond to either instead
# of to baldness. Restricting both pools to older men leaves baldness as the
# only held-out attribute. It costs pool size: 15126 normals rather than 52109,
# which caps n at 7563 (two disjoint pools of n are drawn from it).
# Scenario attribute-glasses is the DUAL: an attribute in NO training image,
# PRESENT in the anomaly. Baldness is a removal -- hair is in every normal image
# and gone from the anomaly; eyeglasses are an invention -- absent from every
# normal image and added in the anomaly. Addition is the more common
# hallucination (the sixth finger is an addition), and the two together say
# whether the direction matters to a detector or only to the generator.
#
# It needs no analogue of the ``Receding_Hairline`` exclusion: CelebA has no
# partial-eyeglasses label, so there is no intermediate value of the attribute
# for the normal pool to span. That makes it a cleaner holdout than baldness.
# Same base filters otherwise (male, not young, no hat), so the two scenarios
# differ in the held-out attribute and nothing else.
_CELEBA_ATTRS = "tpremoli/CelebA-attrs"
_MALE_HAIRED = {"Male": 1, "Bald": -1, "Receding_Hairline": -1,
                "Wearing_Hat": -1, "Young": -1}
_MALE_BALD = {"Male": 1, "Bald": 1, "Wearing_Hat": -1, "Young": -1}
_MALE_BASE = {"Male": 1, "Wearing_Hat": -1, "Young": -1}
_MALE_NO_GLASSES = {**_MALE_BASE, "Eyeglasses": -1}
_MALE_GLASSES = {**_MALE_BASE, "Eyeglasses": 1}


def _folder(root: str, **fixed: Any):
    """A local folder. Each hands128 split is its own folder and its own registry
    key, so ``split`` is recorded on the dataset but selects nothing."""
    def build(split: str = "train", **kwargs: Any) -> RawImageDataset:
        return FolderImageDataset(root, split=split, **{**fixed, **kwargs})

    return build


def _shapes(counts, seed: int, **fixed: Any):
    def build(split: str = "train", **kwargs: Any) -> RawImageDataset:
        return ShapesDataset(counts, split=split, seed=seed, **{**fixed, **kwargs})

    return build


# Scenario count-shapes: a HELD-OUT COUNT. See tailgen/data/shapes.py for the full
# rationale -- in brief, the normal pool holds {2,4,6} objects and the anomaly
# pool {3,5}, so every injected count sits BETWEEN two counts the normal pool
# contains. That is the mode-interpolation failure of Aithal et al. (NeurIPS
# 2024), the mechanism they use to explain hallucinated fingers, and the
# interleaving is what stops "more objects" from being a shortcut: the two
# pools have the same mean count, so total ink has a matched mean across them
# (measured AUROC 0.52, chance is 0.50 -- see experiments/tune_shapes.py).
_SHAPES_KW = dict(n=60000, size=256, base_frac=0.035, size_jitter=0.35)


DATASETS: Dict[str, DatasetSpec] = {
    # --- A: faces --------------------------------------------------------
    "celeba-hq-256": DatasetSpec(
        key="celeba-hq-256",
        builder=_hf("korexyz/celeba-hq-256x256"),
        source="korexyz/celeba-hq-256x256",
        native_size=(256, 256),
        notes="Inlier for ood-faces.",
    ),
    "afhq": DatasetSpec(
        key="afhq",
        builder=_hf("huggan/AFHQ"),
        source="huggan/AFHQ",
        native_size=(512, 512),
        notes="Animal faces; OOD injection for ood-faces.",
    ),
    # --- B: scenes -------------------------------------------------------
    "lsun-church": DatasetSpec(
        key="lsun-church",
        builder=_hf("tglcourse/lsun_church_train"),
        source="tglcourse/lsun_church_train",
        notes="Inlier for ood-scenes.",
    ),
    "lsun-bedroom": DatasetSpec(
        key="lsun-bedroom",
        builder=_hf("pcuenq/lsun-bedrooms"),
        source="pcuenq/lsun-bedrooms",
        notes="OOD injection for ood-scenes.",
    ),
    # --- attribute-bald: held-out attribute, one source split by its labels -----------
    "celeba-male-haired": DatasetSpec(
        key="celeba-male-haired",
        builder=_hf(_CELEBA_ATTRS, force_split="all", name="celeba-male-haired", attr_filter=_MALE_HAIRED),
        source=_CELEBA_ATTRS,
        native_size=(178, 218),
        notes="Inlier for attribute-bald; 19010 rows, all splits, age-matched.",
    ),
    "celeba-male-bald": DatasetSpec(
        key="celeba-male-bald",
        builder=_hf(_CELEBA_ATTRS, force_split="all", name="celeba-male-bald", attr_filter=_MALE_BALD),
        source=_CELEBA_ATTRS,
        native_size=(178, 218),
        notes="Anomaly injection for attribute-bald; 3477 rows, all splits, age-matched.",
    ),
    # --- attribute-glasses: held-out attribute, ADDED rather than removed ---
    "celeba-male-noglasses": DatasetSpec(
        key="celeba-male-noglasses",
        builder=_hf(_CELEBA_ATTRS, force_split="all", name="celeba-male-noglasses",
                    attr_filter=_MALE_NO_GLASSES),
        source=_CELEBA_ATTRS,
        native_size=(178, 218),
        notes="Inlier for attribute-glasses; 22383 rows, all splits, age-matched.",
    ),
    "celeba-male-glasses": DatasetSpec(
        key="celeba-male-glasses",
        builder=_hf(_CELEBA_ATTRS, force_split="all", name="celeba-male-glasses", attr_filter=_MALE_GLASSES),
        source=_CELEBA_ATTRS,
        native_size=(178, 218),
        notes="Anomaly injection for attribute-glasses; 6048 rows, all splits, age-matched.",
    ),
    # --- count-shapes: held-out count, rendered on demand ---------------------------
    "shapes-246": DatasetSpec(
        key="shapes-246",
        builder=_shapes((2, 4, 6), seed=0, **_SHAPES_KW),
        source="tailgen.data.shapes (rendered)",
        native_size=(256, 256),
        notes="Inlier for benchmark count-shapes; 60000 scenes of 2, 4 or 6 objects.",
    ),
    "shapes-35": DatasetSpec(
        key="shapes-35",
        builder=_shapes((3, 5), seed=1, **_SHAPES_KW),
        source="tailgen.data.shapes (rendered)",
        native_size=(256, 256),
        notes="Anomaly injection for benchmark count-shapes; 60000 scenes of 3 or 5 objects.",
    ),
    # --- hands: 11k Hands preprocessed ONCE to 128px, see data/hands128/README.md ---
    # Local folders, not hub repos: the original photos and the build code were
    # deleted, so these PNGs ARE the dataset. The hands zoo's generators are trained
    # on train and scored against reference, which is disjoint from it.
    "hands128-train": DatasetSpec(
        key="hands128-train",
        builder=_folder(os.path.join(_HANDS, "train"), name="hands128-train"),
        source="data/hands128/train",
        native_size=(128, 128),
        notes="Training set of the hands zoo; 1000 uniform 11k-Hands images.",
    ),
    "hands128-reference": DatasetSpec(
        key="hands128-reference",
        builder=_folder(os.path.join(_HANDS, "reference"), name="hands128-reference"),
        source="data/hands128/reference",
        native_size=(128, 128),
        notes="Reference set of the hands zoo; 10000 images disjoint from hands128-train.",
    ),
}


PAIRS: Dict[str, BenchmarkPair] = {
    # Scenario keys name the ANOMALY TYPE first and the domain second, because
    # the type is what the experiment varies and the domain is the control:
    # ood-faces and attribute-bald share a domain, so the difference between
    # them is attributable to the kind of anomaly rather than to the imagery.
    "ood-faces": BenchmarkPair("ood-faces", "celeba-hq-256", "afhq",
                               "Human faces vs. animal faces -- a different dataset entirely",
                               ("faces", "ood")),
    "ood-scenes": BenchmarkPair("ood-scenes", "lsun-church", "lsun-bedroom",
                                "Outdoor churches vs. indoor bedrooms -- a different dataset",
                                ("scenes", "ood")),
    "attribute-bald": BenchmarkPair("attribute-bald", "celeba-male-haired", "celeba-male-bald",
                       "Men with hair vs. bald men, one source split by a held-out attribute",
                       ("faces", "attribute-holdout")),
    "attribute-glasses": BenchmarkPair(
        "attribute-glasses", "celeba-male-noglasses", "celeba-male-glasses",
        "Men without eyeglasses vs men with -- a held-out attribute, ADDED",
        ("faces", "attribute-holdout", "addition")),
    "count-shapes": BenchmarkPair("count-shapes", "shapes-246", "shapes-35",
                       "Scenes of 2/4/6 objects vs 3/5 -- a held-out object count",
                       ("synthetic", "count-holdout")),
}
# The scenario letters, in the order the paper presents them.
_SCENARIO_KEYS = ["ood-faces", "ood-scenes", "attribute-bald",
                  "attribute-glasses", "count-shapes"]
# Allow addressing a pair by its inlier name too.
PAIRS.update({p.inlier: p for p in list(PAIRS.values())})


def list_datasets() -> list[str]:
    return sorted(DATASETS)


def list_pairs() -> list[str]:
    return list(_SCENARIO_KEYS)


def get_dataset(key: str, split: str = "train", **kwargs: Any) -> RawImageDataset:
    """Instantiate a registered dataset by key."""
    if key not in DATASETS:
        raise KeyError(f"Unknown dataset {key!r}; available: {list_datasets()}")
    return DATASETS[key].builder(split=split, **kwargs)


def get_pair(
    key: str,
    split: str = "train",
    ood_split: Optional[str] = None,
    **kwargs: Any,
) -> tuple[RawImageDataset, RawImageDataset]:
    """Return ``(inlier_dataset, ood_dataset)`` for benchmark ``key``."""
    if key not in PAIRS:
        raise KeyError(f"Unknown pair {key!r}; available: {list_pairs()}")
    pair = PAIRS[key]
    return (
        get_dataset(pair.inlier, split=split, **kwargs),
        get_dataset(pair.ood, split=ood_split or split, **kwargs),
    )
