"""Do the embeddings actually move along delta? A paired check on the cached features.

Written to answer a specific doubt: at thumbnail size, noise, blur and JPEG are
nearly invisible to the eye, so the natural worry is that the degradation is not
reaching the extractor at all and the grids are measuring nothing.

The cache holds the SAME images at every level, so the honest measure is paired:
how far each image's own embedding travels from its clean position, divided by
how far apart two DIFFERENT clean images typically are. Near 0 would mean the
extractor cannot see the degradation. Near 1 would mean one image degraded has
moved as far as a different identity.

Reads only existing caches -- no GPU, no re-embedding.

    python tailgen/experiments/embedding_shift.py
    python tailgen/experiments/embedding_shift.py --scenario ood-scenes
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.degradation import get_family, list_families

BACKBONES = ["inception", "clip", "dinov2"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", default="ood-faces")
    ap.add_argument("--families", nargs="+", default=list_families())
    ap.add_argument("--backbones", nargs="+", default=BACKBONES)
    ap.add_argument("--n", type=int, default=2000, help="Rows sampled from the cache.")
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    ap.add_argument("--out", default=os.path.join(REPO, "output",
                                                  "11_degradation_families",
                                                  "embedding_shift.csv"))
    args = ap.parse_args()

    rows = []
    for fam_name in args.families:
        fam = get_family(fam_name)
        suf = "" if fam_name == "elastic" else f"_{fam_name}"
        for bb in args.backbones:
            p = os.path.join(args.cache_dir,
                             f"{args.scenario}_{bb}{suf}_n9500_seed0.npz")
            if not os.path.exists(p):
                print(f"  missing {os.path.basename(p)}", flush=True)
                continue
            with np.load(p) as z:
                clean = z["deg_0"][:args.n].astype(np.float64)
                # The scale this is measured against: a fixed permutation pairs
                # each image with a DIFFERENT one, so the denominator is the
                # everyday distance between two distinct samples of the pool.
                # Fixed points are swapped out -- an image paired with itself
                # would contribute a zero and drag the reference down.
                rng = np.random.RandomState(0)
                perm = rng.permutation(len(clean))
                for _ in range(8):
                    fix = np.where(perm == np.arange(len(perm)))[0]
                    if not len(fix):
                        break
                    for i in fix:
                        j = (i + 1) % len(perm)
                        perm[i], perm[j] = perm[j], perm[i]
                between = float(np.linalg.norm(clean - clean[perm], axis=1).mean())
                for d in fam.levels:
                    key = "deg_" + f"{float(d):g}"
                    if key not in z.files:
                        continue
                    v = z[key][:args.n].astype(np.float64)
                    shift = float(np.linalg.norm(v - clean, axis=1).mean())
                    # The MEAN OF THE PER-SAMPLE cosines, not a ratio of means:
                    # the two differ, and only this one is the quantity a reader
                    # takes "mean cosine similarity" to be.
                    denom = (np.linalg.norm(v, axis=1) *
                             np.linalg.norm(clean, axis=1))
                    cos = float(((v * clean).sum(1) / denom).mean())
                    rows.append({"scenario": args.scenario, "degradation": fam_name,
                                 "backbone": bb, "delta_pct": float(d),
                                 "paired_shift": shift, "between_image": between,
                                 "shift_frac": shift / between, "cosine": cos})
            print(f"  read {os.path.basename(p)}", flush=True)

    if not rows:
        raise SystemExit("no caches read")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\npaired embedding shift / typical distance between two different images")
    for fam_name in args.families:
        s = df[df.degradation == fam_name]
        if s.empty:
            continue
        piv = s.pivot(index="delta_pct", columns="backbone", values="shift_frac")
        print(f"\n--- {fam_name}")
        print(piv.reindex(columns=args.backbones).round(3).to_string())
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
