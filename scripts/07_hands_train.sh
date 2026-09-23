#!/usr/bin/env bash
# STAGE 07 -- train the 128px ADM on data/hands128/train5k.
#
# ~33 HOURS. Meant to run DETACHED, so nothing depends on an SSH session:
#
#   setsid -f nohup bash scripts/07_hands_train.sh > logs/07_hands_train/run.log 2>&1 < /dev/null
#
# The ADM is the paper-critical model and the only hands model the results rest
# on: stage 08 samples it, stage 09 annotates those samples and ranks them. It
# needs both GPUs (543M parameters, global batch 16 split 8+8) and runs 200k
# iterations. A StyleGAN2 and an LDM were also trained on the same 5000 images
# for a like-for-like table; that table is not in the paper and their training
# is not carried here.
#
# SAMPLING IS NOT HERE -- it is stage 08, because the fp32/bf16 choice is worth
# making with the trained model in hand.
#
# PRODUCES
#   checkpoints/hands/adm128/{ema,scheduler}     the annotated model's weights
source "$(dirname "$0")/_lib.sh"

DATA=${DATA:-data/hands128/train5k}
OUT=${OUT:-checkpoints/hands}
ITERS=${ITERS:-200000}

banner "STAGE 07  train the 128px hands ADM  (~33 h)"

need "$DATA" "the hands128 dataset -- see the README"
mkdir -p "$OUT"

if have "$OUT/adm128/ema/diffusion_pytorch_model.safetensors"; then
    skip "the ADM"
else
    log "ADM 128px, DDP over both GPUs, $ITERS iters (~33 h)"
    ITERS="$ITERS" OUT="$OUT/adm128" bash scripts/_train_adm128.sh \
        > "$LOG_DIR/adm128.log" 2>&1 || fail "ADM training ($LOG_DIR/adm128.log)"
    grep -q "saved step $ITERS" "$LOG_DIR/adm128.log" \
        || fail "ADM did not reach its final save"
    log "ADM done: $(grep 'saved step' "$LOG_DIR/adm128.log" | tail -1)"
fi

produced "$OUT/adm128/ema"
summary
