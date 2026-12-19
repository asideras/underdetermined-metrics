#!/usr/bin/env bash
# STAGE 10 -- the two methods figures. Cheap, no GPU, no prerequisites but the
# dataset registry.
#
#   ./scripts/10_supporting_figures.sh
#
# Worth looking at BEFORE spending GPU hours on stage 01: between them they are
# how you check that the degradation axis still preserves content at its top end,
# and that the preprocessing is not quietly handing one backbone more of the
# frame than another.
#
# PRODUCES, all under output/10_supporting_figures/
#   degradation/<scenario>_degradation.png   original -> degraded strips (elastic)
#   degradation/<scenario>_ood.png           the inlier/anomaly contrast
#   degradation/delta_examples.png           the paper's strip: one row of the
#                                            ood-faces, ood-scenes, count-shapes strips
#   degradation/<scenario>_<family>.png      the same for noise, blur and jpeg
#   degradation/<family>_examples.png        the paper strip per family
#   preprocess/<scenario>_preprocess.png     every geometric stage, traced
source "$(dirname "$0")/_lib.sh"

SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
# The degradation families to render. Each brings its own level axis (they are
# in four different units -- see tailgen/degradation.py), so DELTAS is only
# honoured for the elastic family, whose axis the paper fixes.
FAMILIES=${FAMILIES:-"elastic noise blur jpeg"}
DELTAS=${DELTAS:-"0 0.5 1 1.5 2 2.5 3 3.5 4 4.5 5"}
N=${N:-4}
DEG_OUT=${DEG_OUT:-$OUT_DIR/degradation}
PRE_OUT=${PRE_OUT:-$OUT_DIR/preprocess}

banner "STAGE 10  degradation strips and preprocessing traces"

mkdir -p "$DEG_OUT" "$PRE_OUT"

log "1/2  degradation strips, families {$FAMILIES}"
for fam in $FAMILIES; do
    # Only the elastic axis is pinned here; every other family uses its own
    # registered levels, so its figure cannot silently be drawn on the warp's
    # axis in the warp's units.
    extra=""; [ "$fam" = "elastic" ] && extra="--deltas $DELTAS"
    # One subdirectory per family, so the strips group the same way the grids
    # and the ceilings do.
    mkdir -p "$DEG_OUT/$fam"
    python tailgen/experiments/degradation_examples.py --degradation "$fam" \
        --scenarios $SCENARIOS $extra --n_examples "$N" --out "$DEG_OUT/$fam" \
        || fail "degradation_examples $fam"
done

# Traces ONE image per pool through the REAL pipeline, reading the stages off the
# torchvision transform objects the sweep itself uses -- so this cannot drift
# from the pipeline it documents.
log "2/2  preprocessing traces"
python tailgen/experiments/preprocess_trace.py \
    --scenarios $SCENARIOS --out "$PRE_OUT" || fail "preprocess_trace"

produced "$DEG_OUT" "$PRE_OUT"
summary
