"""Pick the shapes generator's ``size_jitter`` so no low-level cue reveals the count.

Scenario D contrasts pools of {2,4,6} against {3,5} objects. That is only a test
of COUNTING if a scorer cannot succeed by measuring something cheaper. Two cues
are available in principle:

  ink   -- fraction of the canvas covered. Equals count x mean object area, so
           it grows with the count whenever object size is held fixed.
  scale -- mean object area. Shrinks with the count whenever ink is held fixed.

Only one of them can be constant, so the generator makes both UNINFORMATIVE by
drawing object areas from a count-independent log-normal of width
``size_jitter``: wider spread means more overlap between the ink distributions
of adjacent counts. This script measures how well each cue separates the two
pools -- AUROC, where 0.5 is chance -- as a function of that width, so the
choice is made on evidence rather than by eye.

Run::

    python experiments/tune_shapes.py --n 1500
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tailgen.data.shapes import ShapesDataset

NORMAL, ANOMALY = (2, 4, 6), (3, 5)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    a = (r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)
    return max(a, 1 - a)  # a cue is diagnostic in either direction


def cues(counts, n, jitter, size, seed, base_frac):
    ds = ShapesDataset(counts, n=n, size=size, seed=seed,
                       size_jitter=jitter, base_frac=base_frac)
    ink, scale = np.empty(n), np.empty(n)
    for i in range(n):
        a = np.array(ds[i].convert("L"))
        fg = a > 60
        ink[i] = fg.mean()
        # mean object area, approximated by ink / count -- the cue a scorer sees
        # is object SCALE, which is what this tracks
        scale[i] = fg.mean() / ds.count_at(i)
    return ink, scale


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jitters", type=float, nargs="+",
                   default=[0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0])
    p.add_argument("--n", type=int, default=1500, help="images per pool per setting")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--base-frac", type=float, default=0.035)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    print(f"pools: normal {NORMAL}  vs  anomaly {ANOMALY}   "
          f"(mean count {np.mean(NORMAL):.1f} vs {np.mean(ANOMALY):.1f})")
    print(f"{args.n} images per pool, {args.size}px, base_frac={args.base_frac}\n")
    print(f"{'size_jitter':>12}{'AUROC ink':>12}{'AUROC scale':>13}{'ink mean n/a':>15}")
    for j in args.jitters:
        ink_n, sc_n = cues(NORMAL, args.n, j, args.size, args.seed, args.base_frac)
        ink_a, sc_a = cues(ANOMALY, args.n, j, args.size, args.seed + 10**6, args.base_frac)
        print(f"{j:>12.2f}{auroc(ink_n, ink_a):>12.3f}{auroc(sc_n, sc_a):>13.3f}"
              f"{ink_n.mean():>8.3f}/{ink_a.mean():<6.3f}")
    print("\n0.500 = the cue carries no information about which pool an image came from.")


if __name__ == "__main__":
    main()
