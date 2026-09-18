#!/usr/bin/env bash
# The ADM reproduction at the spec's own size: 128px, base width 256, 543M parameters.
# Launch ONLY if the 64px run says the recipe is worth it -- this is ~2 days end to end.
#
#   setsid -f nohup bash scripts/train_adm128.sh > logs/train_adm128.log 2>&1 < /dev/null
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
#   python experiments/generate_zoo.py --roster hands --models adm-hands128 \
#       --n 10000 --batch-size 32 --chunk-size 500 --devices cuda:0 cuda:1 \
#       --out output/model_zoo_hands
#   python experiments/score_zoo.py --models stylegan2-hands-psi0.7 stylegan2-hands-psi1 \
#       ddpm-hands ldm-hands adm-hands128 --out output/model_zoo_hands --device cuda:0
#   python experiments/sample_grid.py --out output/model_zoo_hands --models adm-hands128 \
#       --n 100 --cols 10 && python experiments/sample_grid.py --out output/model_zoo_hands \
#       --models adm-hands128 --n 225 --cols 15
#
# NOTE ON THE TABLE. adm-hands128 trains on 5000 images, 4000 of which are in that 10k
# reference, while the other four rows trained on 1000. Its precision/density/CVaR are
# optimistic by construction and the comparison is not like for like until StyleGAN2 and
# the LDM are retrained on data/hands128/train5k too.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-checkpoints/hands/adm128}
ITERS=${ITERS:-200000}
BATCH=${BATCH:-16}
PORT=${PORT:-29521}
mkdir -p logs

torchrun --nproc_per_node=2 --master_port="$PORT" experiments/train_adm.py \
    --data data/hands128/train5k --resolution 128 \
    --base-width 256 --mult 1 1 2 3 4 --res-blocks 3 \
    --out "$OUT" --iters "$ITERS" --batch "$BATCH" \
    --save-every 10000 --log-every 100
