#!/usr/bin/env bash
# STAGE 05 -- the gap and drift ceilings: what the feature space permits, before
# any scorer is chosen.
#
#   ./scripts/01_caches.sh     # prerequisite
#   ./scripts/05_ceilings.sh
#
# Reads the same cache as stages 02 and 04 -- no GPU, a few minutes of CPU per
# backbone -- and estimates two total variation distances per scenario, backbone
# and degradation level: G between hallucinations and inliers, D between inliers
# at consecutive levels. The table reduces them to G at the clean corner and the
# median D over the delta window.
#
# PRODUCES, all under output/05_ceilings/
#   ceilings.csv         G and D at every level, with their split sd
#   ceilings_summary.csv mean/median/std per scenario and extractor, incl. the table cells
source "$(dirname "$0")/_lib.sh"

N=${N:-9500}
SEED=${SEED:-0}
POOL=${POOL:-1900}         # rows per pool per side; D uses 2x this many inliers
PREP=${PREP:-none}         # raw features: the estimate uses nothing but the two pools
SPLITS=${SPLITS:-3}
H=${H:-0.5}                # secant step for D, in delta_pct
D_WINDOW=${D_WINDOW:-"1 4"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
CACHE=${CACHE:-./cache}
OUT=${OUT:-$OUT_DIR}

banner "STAGE 05  gap and drift ceilings"

if have "$OUT/ceilings.csv"; then
    skip "the ceilings sweep"
else
    need "$CACHE" "./scripts/01_caches.sh"
    log "estimating G and D (CPU, minutes per backbone)"
    python tailgen/experiments/ceilings.py \
        --n "$N" --seed "$SEED" --pool "$POOL" --prep "$PREP" --splits "$SPLITS" --h "$H" \
        --backbones $BACKBONES --cache-dir "$CACHE" --out "$OUT" \
        --csv-name ceilings.csv || fail "ceilings"
fi

log "reducing to the summary"
python tailgen/experiments/ceilings_summary.py \
    --in "$OUT" --out "$OUT" --d-window $D_WINDOW || fail "ceilings_summary"

produced "$OUT/ceilings.csv" "$OUT/ceilings_summary.csv"
summary
