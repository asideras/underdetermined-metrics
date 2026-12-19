#!/usr/bin/env bash
# STAGE 04 -- mean vs. tail aggregation: DINOv2, faces (separable) vs. bald (not).
#
#   ./scripts/01_caches.sh              # prerequisite
#   ./scripts/02_underdetermination.sh  # prerequisite: the FD column is JOINED from it
#   ./scripts/04_aggregation.sh
#
# One extractor, one per-sample score, two aggregators. The result the paper
# needs is the ASYMMETRY: the aggregator swap helps on faces and not on bald.
#
# Reads the same feature cache as stages 02 and 03 -- no GPU work beyond k-NN
# distances, no re-embedding -- and joins dinov2_fd from the FINISHED sweep, so
# the FD contours here and in the underdetermination figure are one set of
# numbers by construction rather than by coincidence.
#
# PRODUCES, all under output/04_aggregation/
#   grid_<scenario>.csv, slope_table.csv, slope_by_tau.csv
#   aggregation_2x2.png   Figure A: the 2x2 at one tau
#   aggregation_tau.png   Figure B: the exchange rate against tau
source "$(dirname "$0")/_lib.sh"

N=${N:-9500}
TAU=${TAU:-0.10}          # the tau drawn in Figure A; Figure B sweeps the rest
CACHE=${CACHE:-./cache}
GRID_IN=${GRID_IN:-$REPO/output/02_underdetermination/elastic}  # the finished sweep
OUT=${OUT:-$OUT_DIR}
FIGS=${FIGS:-$OUT_DIR}

banner "STAGE 04  mean vs tail aggregation"

need "$GRID_IN/grid_ood-faces.csv" "./scripts/02_underdetermination.sh"

if have "$OUT/grid_ood-faces.csv" "$OUT/grid_attribute-bald.csv"; then
    skip "the 2x2 grids"
else
    need "$CACHE" "./scripts/01_caches.sh"
    python tailgen/experiments/aggregation_2x2.py \
        --n "$N" --cache-dir "$CACHE" --grid-in "$GRID_IN" --out "$OUT" \
        || fail "aggregation_2x2"
fi

log "figures at tau=$TAU"
python tailgen/experiments/plot_aggregation_2x2.py \
    --in "$OUT" --out "$FIGS" --tau "$TAU" || fail "plot_aggregation_2x2"

produced "$OUT/slope_table.csv" "$FIGS/aggregation_2x2.png" "$FIGS/aggregation_tau.png"
summary
