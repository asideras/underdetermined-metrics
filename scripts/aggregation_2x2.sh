#!/usr/bin/env bash
# Mean vs. tail aggregation, DINOv2, faces (separable) vs. bald (not).
#
# One extractor, one per-sample score, two aggregators. The result the paper
# needs is the ASYMMETRY: the aggregator swap helps on faces and not on bald.
#
# Reads the same feature cache as sweep_grid.py and ad_separability.py -- no GPU
# work beyond k-NN distances, no re-embedding -- and joins dinov2_fd from the
# FINISHED sweep so the FD contours here are the main figure's own numbers.
#
#   ./scripts/aggregation_2x2.sh
set -eu
cd "$(dirname "$0")/.."

N=${N:-9500}
TAU=${TAU:-0.10}          # the tau drawn in Figure A; Figure B sweeps the rest
CACHE=${CACHE:-./cache}
GRID_IN=${GRID_IN:-./output/underdetermination}     # where the finished sweep's FD lives
OUT=${OUT:-./output/aggregation_2x2}
FIGS=${FIGS:-./figures}

python experiments/aggregation_2x2.py \
  --n "$N" --cache-dir "$CACHE" --grid-in "$GRID_IN" --out "$OUT"

python experiments/plot_aggregation_2x2.py \
  --in "$OUT" --out "$FIGS" --tau "$TAU"
