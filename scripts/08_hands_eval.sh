#!/usr/bin/env bash
# STAGE 08 -- evaluate the hands5k roster: generate 10k per model, score, draw.
#
#   ./scripts/07_hands_train.sh    # prerequisite
#   setsid -f nohup bash scripts/08_hands_eval.sh > logs/08_hands_eval/run.log 2>&1 < /dev/null
#
# LONG. The ADM samples in fp32 at 500 respaced steps (~47 GPU-hours for 10k);
# the LDM is ~16 min and StyleGAN2 is minutes. Resumable at chunk granularity:
# generate_zoo.py writes one finished feature file per chunk and skips chunks
# already on disk, so an interrupted run costs at most one chunk.
#
# THE ADM IS WHAT THE PAPER NEEDS from this stage -- stage 09 annotates its
# samples and runs the detector battery on them. The other three rows are the
# like-for-like table around it: every model here trained on the same
# data/hands128/train5k.
#
# PRODUCES, all under output/08_hands_eval/
#   features/{real,<model>}_<backbone>.npy   <- stage 09 reads these
#   {metrics,metrics_wide}.csv
#   grids/                                   the 10x10 and 15x15 sample grids
#   zoo_tails_dinov2_top<PER_BLOCK>.png
source "$(dirname "$0")/_lib.sh"

MODELS=${MODELS:-"stylegan2-hands5k-psi0.7 stylegan2-hands5k-psi1 ldm-hands5k adm-hands128"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
N=${N:-10000}
BATCH=${BATCH:-32}
CHUNK=${CHUNK:-250}
GPUS=${GPUS:-"0 1"}
TAUS=${TAUS:-"0.01 0.02 0.05 0.1 1.0"}
PER_BLOCK=${PER_BLOCK:-100}
OUT=${OUT:-$OUT_DIR}
FIGS=${FIGS:-$OUT_DIR}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
FIRST=$(echo $DEVICES | awk '{print $1}')

banner "STAGE 08  evaluate the hands5k roster"

need checkpoints/hands/adm128/ema "./scripts/07_hands_train.sh"
need checkpoints/hands/stylegan2_5k/best.pkl "./scripts/07_hands_train.sh"
need checkpoints/hands/ldm_5k/pipeline "./scripts/07_hands_train.sh"
need data/hands128/reference "the hands128 dataset build"

# One model at a time, cheapest first, so a failure in the 47-hour ADM pass does
# not cost the three that finish in minutes.
log "phase 1/4  generate {$MODELS} at n=$N on$DEVICES"
for m in $MODELS; do
    python tailgen/experiments/generate_zoo.py --roster hands5k --models "$m" \
        --backbones $BACKBONES --n "$N" --chunk-size "$CHUNK" \
        --batch-size "$BATCH" --devices $DEVICES --out "$OUT" \
        2>&1 | tee -a "$LOG_DIR/generate.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail "generating $m ($LOG_DIR/generate.log)"
done

log "phase 2/4  score: FD, P/R/D/C and CVaR in $BACKBONES"
if have "$OUT/metrics.csv"; then
    skip "scoring"
else
    python tailgen/experiments/score_zoo.py --models $MODELS --backbones $BACKBONES \
        --taus $TAUS --device "$FIRST" --out "$OUT" 2>&1 | tee "$LOG_DIR/score.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail "scoring ($LOG_DIR/score.log)"
fi

log "phase 3/4  sample grids (the sheets stage 09's annotation is drawn from)"
for m in $MODELS; do
    python tailgen/experiments/sample_grid.py --out "$OUT" --models "$m" --n 100 --cols 10 \
        || fail "sample_grid $m n=100"
    python tailgen/experiments/sample_grid.py --out "$OUT" --models "$m" --n 225 --cols 15 \
        || fail "sample_grid $m n=225"
done

log "phase 4/4  panel: worst $PER_BLOCK vs median, DINOv2"
python tailgen/experiments/panel_inversion.py --models $MODELS --select top \
    --per-block "$PER_BLOCK" --cols 10 --backbone dinov2 --tau 0.01 \
    --out "$OUT" --fig-out "$FIGS" 2>&1 | tee "$LOG_DIR/panel.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "panel ($LOG_DIR/panel.log)"

produced "$OUT/metrics.csv" "$OUT/features" "$OUT/grids" \
         "$FIGS/zoo_tails_dinov2_top${PER_BLOCK}.png"
summary
