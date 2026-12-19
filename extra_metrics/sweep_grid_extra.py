"""Run tailgen's own sweep_grid.py with the two extra metrics registered.

    python extra_metrics/sweep_grid_extra.py --metrics toppr apbr \
        --scenario ood-faces --backbone dinov2 --degradation noise --n 9500 \
        --out output/extra_metrics/noise/_dinov2

Every argument is sweep_grid.py's. The only thing this adds is importing
``register`` first, which puts ``toppr`` and ``apbr`` into the same METRICS dict
the script reads, so the grid, the CSV schema, the cell construction and the
reference-side amortisation are the committed code path and not a copy of it.
"""

from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import register  # noqa: F401  -- the import IS the registration

TARGET = os.path.join(REPO, "tailgen", "experiments", "sweep_grid.py")

if __name__ == "__main__":
    sys.argv[0] = TARGET
    runpy.run_path(TARGET, run_name="__main__")
