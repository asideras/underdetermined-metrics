#!/usr/bin/env bash
# Separability study: how well can any admissible detector tell the injected
# anomalies from (degraded) normals, in each backbone's feature space?
#
# Reads the SAME cache as the grid sweep, so it uses no GPU and its numbers are
# computed from bit-identical features. Build the cache first.
#
#   ./scripts/ad_separability.sh
set -u
cd "$(dirname "$0")/.."

N=${N:-9500}
ALPHA=${ALPHA:-0.1}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
CACHE=${CACHE:-./cache}   # inside the repo; gitignored
OUT=${OUT:-"./output/ad_separability"}

python experiments/ad_separability.py \
  --scenarios $SCENARIOS --backbones $BACKBONES --n "$N" --alpha "$ALPHA" \
  --cache-dir "$CACHE" --out "$OUT"
