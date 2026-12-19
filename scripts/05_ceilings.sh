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
DEG=${DEG:-elastic}
POOL=${POOL:-1900}         # rows per pool per side; D uses 2x this many inliers
PREP=${PREP:-none}         # raw features: the estimate uses nothing but the two pools
SPLITS=${SPLITS:-3}
# Secant step for D and the window the reported D is taken over, both in the
# family's own delta units. The step must be the family's level spacing --
# D compares two CACHED levels -- and the window is the middle of its axis,
# excluding the top level, where D is undefined.
case "$DEG" in
    elastic) H=${H:-0.5};  D_WINDOW=${D_WINDOW:-"1 4"} ;;
    noise)   H=${H:-0.5};  D_WINDOW=${D_WINDOW:-"1 4"} ;;
    blur)    H=${H:-0.05}; D_WINDOW=${D_WINDOW:-"0.15 0.35"} ;;
    jpeg)    H=${H:-10};   D_WINDOW=${D_WINDOW:-"20 70"} ;;
    *) fail "no D window configured for degradation '$DEG'" ;;
esac
BACKBONES=${BACKBONES:-"inception clip dinov2"}
# Must name the scenarios whose caches exist for THIS family; ceilings.py would
# otherwise look for all five and stop on the first missing cache.
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
CACHE=${CACHE:-./cache}
# Every family under its own subdirectory, elastic included.
DEG_DIR=$OUT_DIR/$DEG
mkdir -p "$DEG_DIR"
OUT=${OUT:-$DEG_DIR}

banner "STAGE 05  gap and drift ceilings ($DEG)"

if have "$OUT/ceilings.csv"; then
    skip "the ceilings sweep"
else
    need "$CACHE" "./scripts/01_caches.sh"
    log "estimating G and D (CPU, minutes per backbone)"
    python tailgen/experiments/ceilings.py \
        --n "$N" --seed "$SEED" --pool "$POOL" --prep "$PREP" --splits "$SPLITS" --h "$H" \
        --backbones $BACKBONES --scenarios $SCENARIOS --cache-dir "$CACHE" --out "$OUT" \
        --degradation "$DEG" --csv-name ceilings.csv || fail "ceilings"
fi

log "reducing to the summary"
python tailgen/experiments/ceilings_summary.py \
    --in "$OUT" --out "$OUT" --d-window $D_WINDOW || fail "ceilings_summary"

produced "$OUT/ceilings.csv" "$OUT/ceilings_summary.csv"
summary
