#!/usr/bin/env bash
# Unattended remainder of the ADM 64px reproduction: wait for training to finish, then
# sample, score and draw. Meant to run DETACHED, so nothing depends on a Claude session
# or a laptop staying open:
#
#   setsid -f nohup bash scripts/adm64_pipeline.sh > logs/adm64_pipeline.log 2>&1 < /dev/null
#
#   1. wait for experiments/train_adm.py (both ranks) to exit; require its final save
#   2. generate_zoo --roster hands64: 10000 samples at 500 respaced steps over both GPUs,
#      PNGs kept, embedded in Inception/CLIP/DINOv2, against the 10k reference at 64px
#   3. score_zoo: FD, P/R/D/C, A_knn mean and CVaR
#   4. the 10x10 and 15x15 sample grids, and the worst-100 vs median panel
#
# A failed check stops before the next phase, with the reason in the log.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-output/model_zoo_hands64}
CKPT=${CKPT:-checkpoints/hands/adm64}
N=${N:-10000}
BATCH=${BATCH:-32}
FIGS=${FIGS:-figures/hands64}

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }

log "waiting for ADM training"
while pgrep -f "[t]rain_adm.py --data" > /dev/null; do sleep 60; done
grep -q "Traceback" logs/train_adm64.log && fail "training crashed (logs/train_adm64.log)"
grep -q "saved step 200000\|wall-clock cap" logs/train_adm64.log \
  || fail "training did not reach its final save"
[ -d "$CKPT/ema" ] || fail "no EMA weights at $CKPT/ema"
log "training finished: $(grep 'saved step' logs/train_adm64.log | tail -1)"

log "sampling $N images at 500 respaced steps over both GPUs (~2-3 h)"
python experiments/generate_zoo.py --roster hands64 --n "$N" --batch-size "$BATCH" \
  --chunk-size 500 --devices cuda:0 cuda:1 --out "$OUT" 2>&1 | tee logs/adm64_generate.log
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "generation (logs/adm64_generate.log)"

log "scoring"
python experiments/score_zoo.py --models adm-hands64 --out "$OUT" --device cuda:0 \
  2>&1 | tee logs/adm64_score.log
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "scoring (logs/adm64_score.log)"

log "grids and worst-100 panel"
python experiments/sample_grid.py --out "$OUT" --models adm-hands64 --n 100 --cols 10
python experiments/sample_grid.py --out "$OUT" --models adm-hands64 --n 225 --cols 15
python experiments/panel_inversion.py --models adm-hands64 --select top --per-block 100 \
  --cols 10 --backbone dinov2 --tau 0.01 --out "$OUT" --fig-out "$FIGS"

log "DONE -- $OUT (metrics.csv, grids/), $FIGS"
