"""Go between an embedding row and the image that produced it, in both directions.

WHY THIS EXISTS AS A MODULE

The zoo's whole retrieval contract is one sentence -- ROW INDEX IS THE JOIN KEY:
``features/<model>_<be>.npy[i]`` is the embedding of
``images/<model>/<i:06d>.png``, and row i of ``index_<model>.csv`` describes
both. That is verified rather than asserted (re-embedding a PNG returns its own
row as nearest neighbour, with the next-nearest row 222x to 345847x farther
depending on the backbone), but a contract nobody can invoke in one line gets
re-implemented slightly differently in every script until one of the copies is
wrong.

THE ASYMMETRY THIS FILE HIDES. Generated samples have their pixels on disk;
REFERENCE samples do not. Saving 10k more PNGs of images that are already in the
HuggingFace cache would be pure duplication, so ``index_real.csv`` stores the
``dataset_index`` into celeba-hq-256 under materialize's seeded permutation
instead. That is enough to recover the image exactly -- same dataset, same
canonical size and mode, same permutation -- but it is a different code path, and
"the nearest real neighbour of this generated sample" is the first thing anyone
wants once the embeddings exist. :func:`image` takes ``model="real"`` and does
the right thing either way.

Use it as a library::

    from zoo_lookup import load, image, nearest
    F, idx = load(out, "ldm-celebahq", "dinov2")
    rows   = nearest(F[42], load(out, "real", "dinov2")[0], k=5)   # real neighbours
    image(out, "real", rows[0]).save("neighbour.png")

or from the command line, to eyeball a sample next to what it is closest to::

    python experiments/zoo_lookup.py --model ldm-celebahq --rows 42 137 --neighbours 5
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_OUT = os.path.join(REPO, "output", "model_zoo")


def load(out: str, model: str, backbone: str):
    """``(features, index)`` for one (model, backbone). ``model="real"`` works."""
    f = np.load(os.path.join(out, "features", f"{model}_{backbone}.npy"))
    idx = pd.read_csv(os.path.join(out, f"index_{model}.csv")).set_index("row")
    if len(f) != len(idx):
        raise SystemExit(f"{model}/{backbone}: {len(f)} features against {len(idx)} "
                         f"index rows -- these are not the same run")
    return f, idx


@lru_cache(maxsize=2)
def _real_pool(split: str, ref_seed: int, n: int):
    """The reference dataset plus the permutation materialize drew it under.

    Cached because building the HF dataset object is seconds and a neighbour
    query asks for a handful of images at a time. Only the index is reproduced
    here, never the pixels -- images are decoded one at a time on demand.
    """
    from tailgen.data.registry import get_dataset
    from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
    from model_zoo import REAL_DATASET, SCENARIO

    ds = get_dataset(REAL_DATASET, split=split)
    perm = np.random.default_rng(ref_seed).permutation(len(ds))[:n]
    return ds, perm, CANONICAL_SIZES[SCENARIO], canonical_mode_for(SCENARIO, None)


def image(out: str, model: str, row: int, *, split: str = "train",
          ref_seed: int = 0, n: int = 10000):
    """The image at ``row`` as a PIL Image, for a generated model OR for "real".

    Generated rows are read straight off disk -- they are the exact pixels that
    were embedded, which is the reason they were kept. Real rows are decoded from
    the dataset through ``materialize``'s own transform, so the image returned is
    the one the reference features were computed from rather than a differently
    resampled copy of it.
    """
    from PIL import Image

    if model != "real":
        idx = pd.read_csv(os.path.join(out, f"index_{model}.csv")).set_index("row")
        return Image.open(os.path.join(out, idx.at[int(row), "image"])).convert("RGB")

    from tailgen.materialize import T_uint8

    ds, perm, size, cmode = _real_pool(split, ref_seed, n)
    original = ds.transform
    ds.transform = T_uint8(size, cmode)
    try:
        arr = ds[int(perm[int(row)])].permute(1, 2, 0).numpy()
    finally:
        ds.transform = original
    return Image.fromarray(arr)


def nearest(query: np.ndarray, features: np.ndarray, k: int = 5,
            exclude: int | None = None) -> np.ndarray:
    """Row indices of the ``k`` nearest rows of ``features`` to ``query``.

    Plain Euclidean on the RAW features, matching what FD and PRDC are computed
    on. A_knn's own view is L2-normalised (see score_zoo.feature_view); pass
    normalised vectors here if you want to reproduce that ranking rather than an
    ambient-space one.

    ``exclude`` drops one row, for querying a feature matrix with one of its own
    members and not getting the member back.
    """
    d = np.linalg.norm(np.asarray(features) - np.asarray(query)[None, :], axis=1)
    if exclude is not None:
        d[int(exclude)] = np.inf
    return np.argsort(d)[:k]


def main() -> None:
    import argparse

    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--backbone", default="dinov2")
    p.add_argument("--rows", type=int, nargs="+", required=True,
                   help="Feature rows of --model to look up.")
    p.add_argument("--neighbours", type=int, default=5,
                   help="Nearest REFERENCE rows to show beside each query.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--save", default=None, help="Write a contact sheet here.")
    args = p.parse_args()

    F, _ = load(args.out, args.model, args.backbone)
    R, _ = load(args.out, "real", args.backbone)
    cell, cols = 150, 1 + args.neighbours
    sheet = Image.new("RGB", (cell * cols, cell * len(args.rows)), "white")
    for r, row in enumerate(args.rows):
        nn = nearest(F[row], R, k=args.neighbours)
        d = np.linalg.norm(R[nn] - F[row][None, :], axis=1)
        print(f"{args.model} row {row}: nearest real rows {list(nn)} "
              f"at distances {np.round(d, 3).tolist()}")
        sheet.paste(image(args.out, args.model, row).resize((cell, cell)), (0, r * cell))
        for c, j in enumerate(nn):
            sheet.paste(image(args.out, "real", int(j)).resize((cell, cell)),
                        ((c + 1) * cell, r * cell))
    if args.save:
        sheet.save(args.save)
        print(f"[lookup] query in column 0, nearest real neighbours after -> {args.save}")


if __name__ == "__main__":
    main()
