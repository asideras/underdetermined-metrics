#!/usr/bin/env bash
# Original -> degraded strips, one per scenario. Cheap, and worth looking at
# BEFORE spending GPU hours: it is how you check the delta axis still preserves
# content at its top end.
#
#   ./scripts/degradation_figures.sh
set -u
cd "$(dirname "$0")/.."

SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
DELTAS=${DELTAS:-"0 0.5 1 1.5 2 2.5 3 3.5 4 4.5 5"}
OUT=${OUT:-"./figures"}
N=${N:-4}

python experiments/degradation_examples.py \
  --scenarios $SCENARIOS --deltas $DELTAS --n_examples "$N" --out "$OUT"
