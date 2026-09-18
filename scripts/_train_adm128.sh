#!/usr/bin/env bash
# The ADM reproduction at the spec's own size: 128px, base width 256, 543M parameters.
# Launch ONLY if the 64px run says the recipe is worth it -- this is ~2 days end to end.
#
#   setsid -f nohup bash scripts/_train_adm128.sh > logs/train_adm128.log 2>&1 < /dev/null
#
# MEASURED COSTS on the two A6000s (bench, not guesses):
#   training   0.600 s/iter at global batch 16 split 8+8 (DDP)   -> 200k iters  33 h
#   sampling   500 respaced steps, 10000 images, both GPUs       -> 13-18 h
#              (13 h at bf16, more at the fp32 the zoo samples in; see the log's img/s)
#   scoring + grids                                              -> ~20 min
# 5000 images x 200k iters x batch 16 is ~640 epochs, the paper's regime; the 64px run
# is the same recipe at base width 128.
#
# THEN, to evaluate against the same 10k reference the other 128px models used:
#   scripts/08_hands_eval.sh     # generate, score and draw the whole hands5k roster
#
# NOTE ON THE TABLE. Every hands5k model trains on the same data/hands128/train5k,
# 4000 of whose 5000 images are also in the 10k reference, so precision/density/CVaR
# are optimistic by construction -- equally so for every row, which is what makes the
# comparison like for like.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-checkpoints/hands/adm128}
ITERS=${ITERS:-200000}
BATCH=${BATCH:-16}
PORT=${PORT:-29521}
mkdir -p logs

torchrun --nproc_per_node=2 --master_port="$PORT" tailgen/experiments/train_adm.py \
    --data data/hands128/train5k --resolution 128 \
    --base-width 256 --mult 1 1 2 3 4 --res-blocks 3 \
    --out "$OUT" --iters "$ITERS" --batch "$BATCH" \
    --save-every 10000 --log-every 100
