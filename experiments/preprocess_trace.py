"""What each backbone actually sees: the geometry of the preprocessing, per scenario.

Traces ONE image from each pool of a scenario through the real pipeline, stage by
stage, and reports the exact tensor shape after every stage that changes geometry.
The stages are read off the ``torchvision`` transform objects the sweep itself
uses -- nothing here is a hardcoded copy, so this cannot drift from the pipeline
it documents.

The pipeline being traced is the one every experiment uses::

    PIL (W x H)                          native, straight off the hub
      -> CanonicalResize(S, mode)        tailgen.materialize.T_uint8
      -> uint8 (3, S, S)                 the pool tensor the warp is applied to
      -> float / 255
      -> <backbone>_tensor_transform     resize, then centre-crop for CLIP/DINOv2
      -> net

NORMALISATION IS DELIBERATELY DROPPED. ``Normalize`` does not move a pixel, and
displaying its output shows a false-colour image that obscures what the crop did.
Every geometric stage -- and only those -- is kept, so the panels show the true
framing at every step and the printed shapes are the true shapes.

WHAT TO LOOK FOR

  * Panels in a row are drawn to a COMMON pixel scale, so a stage that crops is
    visibly smaller than the one before it. A red dashed rectangle on a panel is
    the region the NEXT stage keeps; everything outside it is discarded.
  * ``kept`` in the printed table is the fraction of the native frame's pixels
    that survive to the backbone, measured by area in native coordinates.
  * THE DOMAIN ROW IS THE ONE TO AUDIT. The pretrained backbones inherit their
    stage-2 transform; the domain-trained one had to choose, so its row is the
    one where a reviewer looks for a thumb on the scale. Two things are visible
    in it directly: it has NO red rectangle at any stage -- it discards nothing
    the canonicalisation kept, where CLIP and DINOv2 both centre-crop (a no-op
    here only because stage 1 already made the frame square) -- and its final
    panel is SMALLER than theirs, 128 against 224 and 299. The resolution is a
    handicap, not an advantage: it is strictly less signal, and fine structure
    like an eyeglass frame is the first thing a downsample costs.

Run::

    python experiments/preprocess_trace.py                     # every scenario
    python experiments/preprocess_trace.py --scenarios attribute-bald --index 3
    python experiments/preprocess_trace.py --path pil          # the PIL pipeline

Outputs one ``<scenario>_preprocess.png`` per scenario under ``--out``, plus the
table on stdout.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tailgen.data.registry import PAIRS, get_dataset, list_pairs
from tailgen.features.preprocess import (
    CANONICAL_SIZES,
    TENSOR_TRANSFORMS,
    CanonicalResize,
    canonical_mode_for,
)
from tailgen.features.preprocess import (
    clip_transform,
    dinov2_transform,
    domain_tensor_transform,
    domain_transform,
    inception_transform,
)
from tailgen.features.domain import DOMAIN_BACKBONES

# The pretrained three, then every registered domain-trained procedure. All of
# the latter share ONE stage-2 transform -- that is the point of it -- so they
# map to the same pair of factories; what differs between them is the weights,
# which move no pixels and so do not appear in this figure.
BACKBONES = ("inception", "clip", "dinov2") + tuple(DOMAIN_BACKBONES)
PIL_TRANSFORMS = {"inception": inception_transform, "clip": clip_transform,
                  "dinov2": dinov2_transform,
                  **{t: domain_transform for t in DOMAIN_BACKBONES}}
TENSOR_BY_BACKBONE = {**TENSOR_TRANSFORMS,
                      **{t: domain_tensor_transform for t in DOMAIN_BACKBONES}}

# Transforms that move pixels. Anything else (ToTensor, Normalize) is a no-op for
# geometry and is skipped rather than applied, so no panel is false-coloured.
GEOMETRIC = (T.Resize, T.CenterCrop)


def hw(x) -> tuple[int, int]:
    """(height, width) of a CHW tensor or a PIL image."""
    return (x.shape[-2], x.shape[-1]) if torch.is_tensor(x) else (x.size[1], x.size[0])


def to_numpy(x) -> np.ndarray:
    if not torch.is_tensor(x):
        return np.array(x.convert("RGB"))
    return (x.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()


def describe(t) -> str:
    """One-line label for a transform, giving its geometric arguments only."""
    if isinstance(t, CanonicalResize):
        return f"CanonicalResize({t.size}, {t.mode!r})"
    if isinstance(t, T.Resize):
        s = t.size
        return f"Resize({tuple(s) if isinstance(s, (list, tuple)) else s})"
    if isinstance(t, T.CenterCrop):
        return f"CenterCrop({tuple(t.size)})"
    return type(t).__name__


def canonical_keep_box(w: int, h: int, size: int, mode: str):
    """The region of a ``w x h`` native frame that ``CanonicalResize`` retains.

    Returns ``(x0, y0, x1, y1)`` in native pixel coordinates, or ``None`` when the
    whole frame survives. In ``crop`` mode the short side is scaled to ``size`` and
    a centred ``size x size`` crop is taken, which in native coordinates is exactly
    the centred square of side ``min(w, h)`` -- independent of ``size``, because
    the resize is isotropic. In ``stretch`` mode nothing is discarded.
    """
    if mode == "stretch" or w == h:
        return None
    m = min(w, h)
    return ((w - m) / 2, (h - m) / 2, (w + m) / 2, (h + m) / 2)


def crop_keep_box(h: int, w: int, ch: int, cw: int):
    """Centred ``ch x cw`` region of an ``h x w`` stage, or None if it keeps all."""
    if ch >= h and cw >= w:
        return None
    return ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)


def trace(img: Image.Image, scenario: str, backbone: str, path: str):
    """Run one image through the pipeline, returning a list of stage records.

    Each record is ``{name, image, hw, keep_box}`` where ``keep_box`` is the
    region of THIS stage that the NEXT stage retains (None if nothing is cut).
    """
    size = CANONICAL_SIZES[scenario]
    mode = canonical_mode_for(scenario)
    w, h = img.size

    stages = [{"name": "native", "image": img, "hw": (h, w),
               "keep_box": canonical_keep_box(w, h, size, mode)}]

    canon = CanonicalResize(size, mode=mode)(img)

    if path == "tensor":
        # exactly materialize.T_uint8 -> embed(): uint8 CHW, then float in [0,1]
        cur = torch.from_numpy(np.array(canon.convert("RGB"), dtype=np.uint8))
        cur = cur.permute(2, 0, 1).contiguous().float().div_(255.0)
        ops = TENSOR_BY_BACKBONE[backbone]().transforms
    else:
        cur = canon
        ops = PIL_TRANSFORMS[backbone]().transforms

    ops = [t for t in ops if isinstance(t, GEOMETRIC)]
    stages.append({"name": f"{describe(CanonicalResize(size, mode=mode))}", "image": cur,
                   "hw": hw(cur), "keep_box": None})

    for i, op in enumerate(ops):
        prev = stages[-1]
        if isinstance(op, T.CenterCrop):
            prev["keep_box"] = crop_keep_box(*prev["hw"], *op.size)
        cur = op(cur)
        stages.append({"name": describe(op), "image": cur, "hw": hw(cur), "keep_box": None})
    return stages


def pick(dataset, index: int, seed: int) -> Image.Image:
    """The ``index``-th image of the seeded permutation -- the same order the
    pools are drawn in, so this is a genuine member of pool position ``index``."""
    perm = np.random.default_rng(seed).permutation(len(dataset))
    return dataset[int(perm[index])]


def survey(scenario: str, n: int, seed: int, split: str) -> None:
    """Per-pool distribution of native shape and of how much of it survives.

    A single traced image cannot answer this: LSUN frames vary in aspect ratio,
    so the centre crop discards a different fraction of every image. If that
    fraction differs SYSTEMATICALLY between the inlier and the anomaly pool then
    the amount of context thrown away correlates with the class label, and the
    crop is a shortcut cue in the same way an anisotropic stretch would be. The
    two pools of a scenario should show the same distribution here.
    """
    pair = PAIRS[scenario]
    size, mode = CANONICAL_SIZES[scenario], canonical_mode_for(scenario)
    print(f"[survey {scenario}] {n} images per pool, canonical {size}px/{mode}")
    for role, key in (("inlier", pair.inlier), ("anomaly", pair.ood)):
        ds = get_dataset(key, split=split)
        perm = np.random.default_rng(seed).permutation(len(ds))[:n]
        ars, kept, shapes = [], [], {}
        for i in perm:
            w, h = ds[int(i)].size
            shapes[(h, w)] = shapes.get((h, w), 0) + 1
            ars.append(w / h)
            box = canonical_keep_box(w, h, size, mode)
            kept.append(1.0 if box is None
                        else ((box[2] - box[0]) * (box[3] - box[1])) / (w * h))
        ars, kept = np.array(ars), np.array(kept)
        top = sorted(shapes.items(), key=lambda kv: -kv[1])[:3]
        print(f"  {role:<7} {key:<22} distinct HxW={len(shapes):<5} "
              f"aspect w/h {ars.mean():.3f}+-{ars.std():.3f} "
              f"[{ars.min():.2f},{ars.max():.2f}]   "
              f"kept {kept.mean():.1%}+-{kept.std():.1%} [{kept.min():.1%},{kept.max():.1%}]")
        print(f"          most common: "
              + ", ".join(f"{h}x{w} x{c}" for (h, w), c in top))


def draw(scenario: str, rows, out_dir: str, dpi: int, path: str,
         scale: str = "figure") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ncol = max(len(st) for _, _, st in rows)
    # Panels are square (both axis limits are the row's pixel extent) and keep an
    # equal aspect, so the figure has to allocate a square per cell plus room for
    # the two-line title above it -- otherwise the titles land on the row above.
    nrow = len(rows)
    cell, title_h, top_h = 2.6, 0.62, 1.30  # top_h: the 3-line suptitle
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(cell * ncol, (cell + title_h) * nrow + top_h))
    # ONE pixel scale, so that every panel in the figure is directly comparable:
    # a 224x224 crop is drawn at the same size wherever it appears, and a stage
    # drawn smaller than its neighbour really did lose pixels.
    #
    # Scaling per ROW instead (scale="row") normalises each row by its own
    # largest stage. That still shows crops WITHIN a row, but it silently
    # rescales rows against each other -- a pool whose native frame is larger
    # gets its whole row shrunk, which reads as "these images are smaller" when
    # nothing of the sort is true. Hence the figure-wide default.
    figure_M = max(max(st["hw"]) for _, _, stages in rows for st in stages)
    for r, (role, backbone, stages) in enumerate(rows):
        M = figure_M if scale == "figure" else max(max(s["hw"]) for s in stages)
        for c in range(ncol):
            ax = axes[r][c]
            ax.set_xlim(0, M); ax.set_ylim(M, 0)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c >= len(stages):
                continue
            st = stages[c]
            h, w = st["hw"]
            x0, y0 = (M - w) / 2, (M - h) / 2
            ax.imshow(to_numpy(st["image"]), extent=[x0, x0 + w, y0 + h, y0])
            ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec="0.55", lw=0.6))
            if st["keep_box"] is not None:
                bx0, by0, bx1, by1 = st["keep_box"]
                ax.add_patch(Rectangle((x0 + bx0, y0 + by0), bx1 - bx0, by1 - by0,
                                       fill=False, ec="red", lw=1.4, ls="--"))
            ax.set_title(f"{st['name']}\n{h}x{w}", fontsize=8)
        axes[r][0].set_ylabel(f"{role}\n{backbone}", fontsize=9)
        axes[r][0].get_yaxis().set_visible(True)
        axes[r][0].set_yticks([])

    pair = PAIRS[scenario]
    fig.suptitle(
        f"scenario {scenario}  --  {pair.inlier} vs {pair.ood}\n"
        f"canonical {CANONICAL_SIZES[scenario]}px / {canonical_mode_for(scenario)}"
        f"   |   {path} path   |   red dashed = region the next stage keeps\n"
        f"all shapes HxW   |   panels drawn to a common pixel scale"
        f" ({scale}-wide, 1 unit = {figure_M} px across)",
        fontsize=11)
    fig.subplots_adjust(top=1 - top_h / fig.get_figheight(),
                        hspace=title_h / cell, wspace=0.06,
                        left=0.06, right=0.99, bottom=0.02)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{scenario}_preprocess.png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list_pairs())
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    ap.add_argument("--index", type=int, default=0,
                    help="Position in the seeded pool permutation to trace.")
    ap.add_argument("--seed", type=int, default=0, help="Must match the sweep's --seed.")
    ap.add_argument("--path", default="tensor", choices=["tensor", "pil"],
                    help="tensor: the batched path the sweep runs. pil: the "
                         "single-image path. Same geometry, different resampler.")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=os.path.join(REPO, "figures", "preprocess"))
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--scale", default="figure", choices=["figure", "row"],
                    help="Pixel scale panels are drawn to. figure: one scale for "
                         "everything, so panels are comparable across rows. row: "
                         "each row normalised by its own largest stage.")
    ap.add_argument("--survey", type=int, default=0, metavar="N",
                    help="Also report native-shape and kept-fraction DISTRIBUTIONS "
                         "over N images per pool. One traced image cannot show "
                         "whether the crop treats the two pools alike.")
    args = ap.parse_args()

    hdr = (f"{'sc':<3} {'role':<7} {'source':<22} {'backbone':<10} {'native':>10} "
           f"{'canonical':>14} {'-> backbone':>26} {'kept':>7}")
    print(hdr)
    print("-" * len(hdr))

    for scenario in args.scenarios:
        pair = PAIRS[scenario]
        size, mode = CANONICAL_SIZES[scenario], canonical_mode_for(scenario)
        rows = []
        for role, key in (("inlier", pair.inlier), ("anomaly", pair.ood)):
            ds = get_dataset(key, split=args.split)
            img = pick(ds, args.index, args.seed).convert("RGB")
            w, h = img.size
            box = canonical_keep_box(w, h, size, mode)
            kept_native = 1.0 if box is None else \
                ((box[2] - box[0]) * (box[3] - box[1])) / (w * h)
            for backbone in args.backbones:
                stages = trace(img, scenario, backbone, args.path)
                rows.append((role, backbone, stages))
                # every crop AFTER canonicalisation compounds onto that fraction
                kept = kept_native
                for st in stages[1:]:
                    if st["keep_box"] is not None:
                        bx0, by0, bx1, by1 = st["keep_box"]
                        sh, sw = st["hw"]
                        kept *= ((bx1 - bx0) * (by1 - by0)) / (sh * sw)
                chain = " -> ".join(f"{s['hw'][0]}x{s['hw'][1]}" for s in stages[2:])
                print(f"{scenario:<3} {role:<7} {key:<22} {backbone:<10} "
                      f"{f'{h}x{w}':>10} {f'{size}x{size} {mode[:2]}':>14} "
                      f"{chain:>26} {kept:>6.1%}")
        print("-" * len(hdr))
        print(f"  -> {draw(scenario, rows, args.out, args.dpi, args.path, args.scale)}")
        if args.survey:
            survey(scenario, args.survey, args.seed, args.split)
        print()


if __name__ == "__main__":
    main()
