#!/usr/bin/env bash
# Train all three 128px hands models on data/hands128/train5k (5000 images), in the only
# order two GPUs allow. Meant to run DETACHED:
#
#   setsid -f nohup bash scripts/hands128_pipeline.sh > logs/hands128_pipeline.log 2>&1 < /dev/null
#
# WHY THIS ORDER. The ADM is the paper-critical model and the only one that needs both
# GPUs (543M parameters, global batch 16 split 8+8); StyleGAN2 and the LDM each fit on
# one. Measured costs:
#
#   phase 1  ADM 128px, DDP over both GPUs, 200k iters          ~33 h
#   phase 2  StyleGAN2 on GPU0 (5000 kimg)        ~16 h   |  in parallel, one GPU each
#            LDM on GPU1 (150k steps)             ~ 5 h   |
#
# so every model is trained at ~49 h. Running them side by side from the start would
# have slowed the ADM by more than it saved, and the ADM's 200k iterations are the
# long pole either way.
#
# SAMPLING IS NOT HERE. 10k samples at 500 respaced steps is another 13 h (bf16) to 24 h
# (fp32) for the ADM alone, and the fp32/bf16 choice is worth making with the trained
# model in hand. StyleGAN2 is minutes and the LDM ~16 min.
set -u
cd "$(dirname "$0")/.."
DATA=${DATA:-data/hands128/train5k}
OUT=${OUT:-checkpoints/hands}
KIMG=${KIMG:-5000}
STEPS=${STEPS:-150000}
ITERS=${ITERS:-200000}

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }

log "phase 1/2: ADM 128px, DDP over both GPUs, $ITERS iters (~33 h)"
ITERS="$ITERS" OUT="$OUT/adm128" bash scripts/train_adm128.sh > logs/train_adm128.log 2>&1 \
  || fail "ADM training (logs/train_adm128.log)"
grep -q "saved step $ITERS" logs/train_adm128.log || fail "ADM did not reach its final save"
log "ADM 128px done: $(grep 'saved step' logs/train_adm128.log | tail -1)"

log "phase 2/2: StyleGAN2 on GPU0 and LDM on GPU1, in parallel"
CUDA_VISIBLE_DEVICES=0 nohup python vendor/stylegan3/train.py \
    --outdir="$PWD/$OUT/stylegan2_5k" --cfg=stylegan2 --data="$PWD/$DATA" \
    --gpus=1 --batch=32 --gamma=0.1 --mirror=1 --cbase=16384 \
    --kimg="$KIMG" --snap=100 --metrics=fid50k_full --workers=4 \
    > logs/train_hands5k_stylegan2.log 2>&1 &
SG=$!
nohup python experiments/train_diffusion.py --space latent --out "$OUT/ldm_5k" \
    --data "$DATA" --device cuda:1 --steps "$STEPS" --save-every 10000 \
    > logs/train_hands5k_ldm.log 2>&1 &
LDM=$!
wait $LDM || fail "LDM training (logs/train_hands5k_ldm.log)"
log "LDM done"
wait $SG || fail "StyleGAN2 training (logs/train_hands5k_stylegan2.log)"
log "StyleGAN2 done -- link the chosen snapshot as $OUT/stylegan2_5k/best.pkl before evaluating"

log "DONE -- all three 128px models trained on $DATA"
