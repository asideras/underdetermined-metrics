"""Print a finished grid's two axes, one per line: alphas, then deltas.

Used by scripts/run_method.sh so a method run inherits its (alpha, delta) cells
from the completed baseline run instead of restating them -- restating is how
the two silently stop being the same experiment.
"""

import os
import sys

import pandas as pd

if len(sys.argv) != 2:
    raise SystemExit("usage: grid_axes.py <grid_scenario.csv>")
path = sys.argv[1]
if not os.path.exists(path):
    raise SystemExit(f"no finished baseline grid at {path} -- "
                     f"run ./scripts/underdetermination.sh first")
df = pd.read_csv(path)
print(" ".join(f"{a:g}" for a in sorted(df["alpha"].unique())))
print(" ".join(f"{d:g}" for d in sorted(df["delta_pct"].unique())))
