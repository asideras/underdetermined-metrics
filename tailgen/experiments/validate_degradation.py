"""Validation: is the degradation pipeline the same for every family, and are
the embedding shifts real?

Four checks, strongest first. Run it whenever the degradation code changes.

  A  delta = 0 is the exact identity, so deg_0 must be BIT-IDENTICAL across the
     four family caches. Four pipelines run on four days agreeing to the last
     bit is the strongest available evidence that they are one pipeline.
  B  A cached degraded level is reproducible from scratch: rebuild the pool,
     degrade with the same seeded generator, embed through the same path, and
     compare. Only the first chunk is rebuilt, because degrade() chunks at 256
     and consumes the generator per chunk.
  C  Embedding is deterministic, so a measured shift is never embedding noise.
  D  Calibration. A shift is only meaningful against known perturbations: an
     invisible brightness step should move the embedding barely at all, and a
     horizontal flip -- every pixel changed, content perfectly preserved -- is
     the control that says whether these spaces are perceptual.

    python tailgen/experiments/validate_degradation.py
    python tailgen/experiments/validate_degradation.py --checks A
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.data.registry import PAIRS, get_dataset
from tailgen.degradation import degrade, get_family, mean_psnr
from tailgen.features.embed import embed
from tailgen.features.extractors import get_extractor
from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
from tailgen.materialize import materialize

FAMS = ["elastic", "noise", "blur", "jpeg"]
CHUNK = 256   # must equal degrade()'s chunk, or the generator stream differs


def stem(cache, sc, bb, fam, n, seed):
    suf = "" if fam == "elastic" else f"_{fam}"
    return os.path.join(cache, f"{sc}_{bb}{suf}_n{n}_seed{seed}.npz")


def check_a(args) -> bool:
    print("A  delta=0 bit-identical across families")
    ok = True
    for sc in args.scenarios:
        for bb in args.backbones:
            got = {}
            for fam in FAMS:
                p = stem(args.cache_dir, sc, bb, fam, args.n, args.seed)
                if os.path.exists(p):
                    with np.load(p) as z:
                        got[fam] = (z["deg_0"], z["ref"])
            if len(got) < 2:
                continue
            base_d, base_r = got["elastic"]
            wd = max(float(np.abs(d - base_d).max()) for d, _ in got.values())
            wr = max(float(np.abs(r - base_r).max()) for _, r in got.values())
            ok &= (wd == 0.0 and wr == 0.0)
            print(f"     {sc:14s} {bb:10s} {len(got)} families  "
                  f"deg_0 max|diff|={wd:g}  ref max|diff|={wr:g}")
    return ok


def check_bc(args) -> bool:
    print("\nB  cached degraded features reproduce from scratch   "
          "C  embedding determinism")
    sc = args.scenarios[0]
    size = CANONICAL_SIZES[sc]
    cmode = canonical_mode_for(sc)
    ds = get_dataset(PAIRS[sc].inlier, split=args.split)
    pool = materialize(ds, n=CHUNK, offset=args.n, canonical_size=size,
                       canonical_mode=cmode, seed=args.seed,
                       num_workers=2, verbose=False)
    ok = True
    for bb in args.backbones:
        fe = get_extractor(bb, device=args.device)
        a = embed(pool, fe, args.batch, args.device)
        b = embed(pool, fe, args.batch, args.device)
        det = float(np.abs(a - b).max())
        ok &= (det == 0.0)
        print(f"     {bb:10s} determinism max|diff|={det:g}")
        for fam_name in FAMS:
            fam = get_family(fam_name)
            p = stem(args.cache_dir, sc, bb, fam_name, args.n, args.seed)
            if not os.path.exists(p):
                continue
            levels = [fam.levels[len(fam.levels) // 2], fam.levels[-1]]
            with np.load(p) as z:
                for d in levels:
                    key = "deg_" + f"{float(d):g}"
                    if key not in z.files:
                        continue
                    g = torch.Generator(device=args.device).manual_seed(args.seed)
                    deg = degrade(pool, float(d), family=fam.name, res=size,
                                  device=args.device, generator=g)
                    diff = float(np.abs(embed(deg, fe, args.batch, args.device)
                                        - z[key][:CHUNK]).max())
                    ok &= (diff == 0.0)
                    print(f"     {bb:10s} {fam_name:8s} d={float(d):<6g} "
                          f"max|feat diff| vs cache = {diff:g}")
        del fe
        torch.cuda.empty_cache()
    return ok


def check_d(args) -> None:
    print("\nD  calibration: shift against perturbations of known size")
    sc = args.scenarios[0]
    size = CANONICAL_SIZES[sc]
    ds = get_dataset(PAIRS[sc].inlier, split=args.split)
    pool = materialize(ds, n=CHUNK, offset=args.n, canonical_size=size,
                       canonical_mode=canonical_mode_for(sc), seed=args.seed,
                       num_workers=2, verbose=False)

    def seeded(d, fam):
        g = torch.Generator(device=args.device).manual_seed(args.seed)
        return degrade(pool, d, family=fam, res=size, device=args.device, generator=g)

    cases = {
        "+1/255 brightness": (pool.short() + 1).clamp(0, 255).to(torch.uint8),
        "+4/255 brightness": (pool.short() + 4).clamp(0, 255).to(torch.uint8),
        "blur d=0.1% (dead)": seeded(0.1, "blur"),
        "JPEG q=99 (d=1)": seeded(1.0, "jpeg"),
        "noise d=0.5%": seeded(0.5, "noise"),
        "horizontal flip": torch.flip(pool, dims=[-1]),
        "noise d=5%": seeded(5.0, "noise"),
        "blur d=0.4%": seeded(0.4, "blur"),
        "jpeg d=80%": seeded(80.0, "jpeg"),
        "elastic d=5%": seeded(5.0, "elastic"),
    }
    for bb in args.backbones:
        fe = get_extractor(bb, device=args.device)
        clean = embed(pool, fe, args.batch, args.device).astype(np.float64)
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(clean))
        for _ in range(8):
            fix = np.where(perm == np.arange(len(perm)))[0]
            if not len(fix):
                break
            for i in fix:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        R = float(np.linalg.norm(clean - clean[perm], axis=1).mean())
        print(f"\n     === {bb}")
        print(f"     {'perturbation':22s}{'mean|dpix|':>11s}{'PSNR dB':>9s}{'shift/R':>9s}")
        for name, img in cases.items():
            f = embed(img, fe, args.batch, args.device).astype(np.float64)
            s = float(np.linalg.norm(f - clean, axis=1).mean())
            print(f"     {name:22s}{float((img.float()-pool.float()).abs().mean()):11.3f}"
                  f"{mean_psnr(pool, img):9.1f}{s / R:9.3f}")
        del fe
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checks", default="ABCD")
    ap.add_argument("--scenarios", nargs="+", default=["ood-faces", "count-shapes"])
    ap.add_argument("--backbones", nargs="+", default=["clip", "inception", "dinov2"])
    ap.add_argument("--n", type=int, default=9500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    args = ap.parse_args()

    ok = True
    if "A" in args.checks:
        ok &= check_a(args)
    if "B" in args.checks or "C" in args.checks:
        ok &= check_bc(args)
    if "D" in args.checks:
        check_d(args)
    print(f"\n{'ALL EXACT CHECKS PASSED' if ok else 'A CHECK FAILED -- see above'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
