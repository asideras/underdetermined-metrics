#!/usr/bin/env bash
# STAGE 03 -- the separability study: how well can ANY admissible detector tell the
# injected anomalies from (degraded) normals, in each backbone's feature space?
#
#   ./scripts/01_caches.sh          # prerequisite
#   ./scripts/03_ad_separability.sh
#
# Reads the SAME cache as the grid sweep, so it uses no GPU and its numbers are
# computed from bit-identical features. Eight unsupervised detectors plus a
# supervised ceiling, so a flat result cannot be blamed on one scoring rule.
#
# PRODUCES, all under output/03_ad_separability/
#   ad_clip_inception_dinov2.csv   every detector x scenario
#   ad_separability_<backbone>.png the diagnostic panels
#   ad_separability_main.png       the main-text figure
source "$(dirname "$0")/_lib.sh"

N=${N:-9500}
ALPHA=${ALPHA:-0.1}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
CACHE=${CACHE:-./cache}
OUT=${OUT:-$OUT_DIR}
FIGS=${FIGS:-$OUT_DIR}

# The CSV is named after the backbones it covers.
CSV="$OUT/ad_$(echo "$BACKBONES" | tr ' ' '_').csv"

banner "STAGE 03  anomaly-detector separability"


if have "$CSV"; then
    skip "the detector battery ($CSV)"
else
    need "$CACHE" "./scripts/01_caches.sh"
    log "fitting 8 unsupervised detectors + the supervised ceiling (CPU, minutes)"
    python tailgen/experiments/ad_separability.py \
        --scenarios $SCENARIOS --backbones $BACKBONES --n "$N" --alpha "$ALPHA" \
        --cache-dir "$CACHE" --out "$OUT" || fail "ad_separability"
fi

log "main-text figure"
python tailgen/experiments/plot_ad_separability_main.py \
    --csv "$CSV" --scenarios $SCENARIOS \
    --out "$FIGS/ad_separability_main.png" || fail "plot_ad_separability_main"

produced "$CSV" "$FIGS/ad_separability_main.png"
summary
