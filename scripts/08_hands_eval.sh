#!/usr/bin/env bash
# STAGE 08 -- sample the hands ADM and embed it: the features stage 09 reads.
#
#   ./scripts/07_hands_train.sh    # prerequisite
#   setsid -f nohup bash scripts/08_hands_eval.sh > logs/08_hands_eval/run.log 2>&1 < /dev/null
#
# LONG. The ADM samples in fp32 at 500 respaced steps (~47 GPU-hours for 10k).
# Resumable at chunk granularity: generate_zoo.py writes one finished feature
# file per chunk and skips chunks already on disk, so an interrupted run costs at
# most one chunk.
#
# The 225-cell sheet is what the hand annotation was drawn on, so the grids are
# part of stage 09's provenance rather than a figure: the labels in
# manual_annotations/hands128_adm/ are cell numbers on that sheet.
#
# PRODUCES, all under output/08_hands_eval/
#   features/{real,adm-hands128}_<backbone>.npy   <- stage 09 reads these
#   grids/                                        the 10x10 and 15x15 sample sheets
source "$(dirname "$0")/_lib.sh"

MODELS=${MODELS:-"adm-hands128"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
N=${N:-10000}
BATCH=${BATCH:-32}
CHUNK=${CHUNK:-250}
GPUS=${GPUS:-"0 1"}
OUT=${OUT:-$OUT_DIR}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done

banner "STAGE 08  sample and embed the hands ADM"

need checkpoints/hands/adm128/ema "./scripts/07_hands_train.sh"
need data/hands128/reference "the hands128 dataset build"

log "phase 1/2  generate {$MODELS} at n=$N on$DEVICES"
for m in $MODELS; do
    python tailgen/experiments/generate_zoo.py --roster hands5k --models "$m" \
        --backbones $BACKBONES --n "$N" --chunk-size "$CHUNK" \
        --batch-size "$BATCH" --devices $DEVICES --out "$OUT" \
        2>&1 | tee -a "$LOG_DIR/generate.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail "generating $m ($LOG_DIR/generate.log)"
done

log "phase 2/2  sample sheets (what stage 09's annotation was drawn from)"
for m in $MODELS; do
    python tailgen/experiments/sample_grid.py --out "$OUT" --models "$m" --n 100 --cols 10 \
        || fail "sample_grid $m n=100"
    python tailgen/experiments/sample_grid.py --out "$OUT" --models "$m" --n 225 --cols 15 \
        || fail "sample_grid $m n=225"
done

produced "$OUT/features" "$OUT/grids"
summary
