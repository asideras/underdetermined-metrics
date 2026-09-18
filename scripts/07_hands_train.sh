#!/usr/bin/env bash
# STAGE 07 -- train the three 128px hands models on data/hands128/train5k.
#
# ~49 HOURS. Meant to run DETACHED, so nothing depends on an SSH session:
#
#   setsid -f nohup bash scripts/07_hands_train.sh > logs/07_hands_train/run.log 2>&1 < /dev/null
#
# WHY THIS ORDER. The ADM is the paper-critical model -- it is the one whose
# samples get hand-annotated in stage 09 -- and the only one that needs both GPUs
# (543M parameters, global batch 16 split 8+8); StyleGAN2 and the LDM each fit on
# one. Measured costs:
#
#   phase 1  ADM 128px, DDP over both GPUs, 200k iters          ~33 h
#   phase 2  StyleGAN2 on GPU0 (5000 kimg)        ~16 h   |  in parallel, one GPU each
#            LDM on GPU1 (150k steps)             ~ 5 h   |
#
# so every model is trained at ~49 h. Running them side by side from the start
# would have slowed the ADM by more than it saved, and the ADM's 200k iterations
# are the long pole either way.
#
# SAMPLING IS NOT HERE -- it is stage 08, because the fp32/bf16 choice is worth
# making with the trained model in hand.
#
# PRODUCES
#   checkpoints/hands/adm128/{ema,scheduler}     the annotated model's weights
#   checkpoints/hands/stylegan2_5k/best.pkl
#   checkpoints/hands/ldm_5k/pipeline
source "$(dirname "$0")/_lib.sh"

DATA=${DATA:-data/hands128/train5k}
OUT=${OUT:-checkpoints/hands}
KIMG=${KIMG:-5000}
STEPS=${STEPS:-150000}
ITERS=${ITERS:-200000}

banner "STAGE 07  train the hands5k models  (~49 h)"

need "$DATA" "the hands128 dataset build (data/hands128/README.md)"
need vendor/stylegan3 "./scripts/00_prereqs.sh"
mkdir -p "$OUT"

# ---- phase 1: the ADM -----------------------------------------------------
if have "$OUT/adm128/ema/diffusion_pytorch_model.safetensors"; then
    skip "phase 1, ADM 128px"
else
    log "phase 1/2: ADM 128px, DDP over both GPUs, $ITERS iters (~33 h)"
    ITERS="$ITERS" OUT="$OUT/adm128" bash scripts/_train_adm128.sh \
        > "$LOG_DIR/adm128.log" 2>&1 || fail "ADM training ($LOG_DIR/adm128.log)"
    grep -q "saved step $ITERS" "$LOG_DIR/adm128.log" \
        || fail "ADM did not reach its final save"
    log "ADM done: $(grep 'saved step' "$LOG_DIR/adm128.log" | tail -1)"
fi

# ---- phase 2: StyleGAN2 and the LDM, one GPU each -------------------------
sg_done() { have "$OUT"/stylegan2_5k/*/network-snapshot-*.pkl; }
ldm_done() { have "$OUT/ldm_5k/pipeline"; }

if sg_done && ldm_done; then
    skip "phase 2, StyleGAN2 and the LDM"
else
    log "phase 2/2: StyleGAN2 on GPU0 and the LDM on GPU1, in parallel"
    SG=""; LDM=""
    if sg_done; then
        skip "  StyleGAN2"
    else
        CUDA_VISIBLE_DEVICES=0 nohup python vendor/stylegan3/train.py \
            --outdir="$PWD/$OUT/stylegan2_5k" --cfg=stylegan2 --data="$PWD/$DATA" \
            --gpus=1 --batch=32 --gamma=0.1 --mirror=1 --cbase=16384 \
            --kimg="$KIMG" --snap=100 --metrics=fid50k_full --workers=4 \
            > "$LOG_DIR/stylegan2.log" 2>&1 &
        SG=$!
    fi
    if ldm_done; then
        skip "  LDM"
    else
        nohup python tailgen/experiments/train_diffusion.py --space latent --out "$OUT/ldm_5k" \
            --data "$DATA" --device cuda:1 --steps "$STEPS" --save-every 10000 \
            > "$LOG_DIR/ldm.log" 2>&1 &
        LDM=$!
    fi
    [ -n "$LDM" ] && { wait $LDM || fail "LDM training ($LOG_DIR/ldm.log)"; log "LDM done"; }
    [ -n "$SG" ] && { wait $SG || fail "StyleGAN2 training ($LOG_DIR/stylegan2.log)"; log "StyleGAN2 done"; }
fi

# ---- pick the StyleGAN2 snapshot -----------------------------------------
# FID against the 5K training set every 400 kimg is a divergence monitor and the
# snapshot criterion, never a reported number. The kimg-0 snapshot is excluded
# because it is untrained.
if have "$OUT/stylegan2_5k/best.pkl"; then
    skip "StyleGAN2 snapshot selection"
else
    RUN=$(ls -d "$OUT"/stylegan2_5k/*/ 2>/dev/null | tail -1)
    [ -n "$RUN" ] || fail "no StyleGAN2 run directory under $OUT/stylegan2_5k"
    BEST=$(python - "$RUN" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(os.path.join(sys.argv[1], "metric-fid50k_full.jsonl"))]
rows = [r for r in rows if not r["snapshot_pkl"].endswith("-000000.pkl")]
b = min(rows, key=lambda r: r["results"]["fid50k_full"])
print(b["snapshot_pkl"], b["results"]["fid50k_full"])
PY
) || fail "reading $RUN/metric-fid50k_full.jsonl"
    PKL=${BEST%% *}
    [ -f "$RUN/$PKL" ] || fail "best snapshot $RUN/$PKL missing"
    ln -sfn "$(basename "$RUN")/$PKL" "$OUT/stylegan2_5k/best.pkl"
    echo "$BEST  (lowest fid50k_full vs the 5K training set, kimg-0 excluded)" \
        > "$OUT/stylegan2_5k/best.txt"
    log "StyleGAN2 best snapshot: $BEST"
fi

produced "$OUT/adm128/ema" "$OUT/stylegan2_5k/best.pkl" "$OUT/ldm_5k/pipeline"
summary
