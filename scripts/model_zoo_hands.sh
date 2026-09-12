#!/usr/bin/env bash
# The hands zoo, evaluated exactly as the CelebA zoo: generate, score, table, panels.
#
#   ./scripts/train_hands.sh       # first: checkpoints/hands/{stylegan2/best.pkl, ddpm, ldm}
#   ./scripts/model_zoo_hands.sh
#
# SMOKE TEST -- 64 samples, every phase end to end in minutes, against any checkpoint
# directory laid out like checkpoints/hands (e.g. from a few-kimg / few-hundred-step run):
#
#   HANDS_CKPT=<dir> N=64 PER_BLOCK=4 \
#     OUT=./output/model_zoo_hands_smoke FIGS=./output/model_zoo_hands_smoke/figs \
#     ./scripts/model_zoo_hands.sh
#
# WHAT IS KEPT, so a metric added later needs no regeneration and no re-embedding:
#   $OUT/images/<model>/<row>.png     the exact pixels that were embedded
#   $OUT/features/<model>_<be>.npy    row-aligned with index_<model>.csv (row, seed, image)
#   $OUT/features/real_<be>.npy       row-aligned with index_real.csv (row, dataset_index, image)
#   $OUT/scores/<model>_<be>.npy      per-sample A_knn, same rows
# `row` is the join key between an image and its embedding, both ways.
#
# WHERE THE TIME GOES (measured on the smoke checkpoints, batch 32, both GPUs):
#   stylegan2-hands-psi*   ~1 min each
#   ddpm-hands             ancestral 1000 steps, 2.56 s/img  -> ~3.6 h
#   ldm-hands              DDIM 200 steps, 0.19 s/img        -> ~16 min
set -u
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"stylegan2-hands-psi0.7 stylegan2-hands-psi1 ddpm-hands ldm-hands"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
N=${N:-10000}
GPUS=${GPUS:-"0 1"}
BATCH=${BATCH:-32}
# Rows per resumable chunk: the worst-case loss if the ~3.6 h DDPM pass is interrupted.
CHUNK=${CHUNK:-1000}
# tau=1.0 is the control (CVaR_1 IS the mean); the reported taus are 0.01 0.02 0.05 0.1.
TAUS=${TAUS:-"0.01 0.02 0.05 0.1 1.0"}
PER_BLOCK=${PER_BLOCK:-25}
OUT=${OUT:-./output/model_zoo_hands}
# Separate from ./figures: the panel and table filenames are the CelebA zoo's.
FIGS=${FIGS:-./figures/hands}
TAG=$(basename "$OUT")

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
FIRST=$(echo $DEVICES | awk '{print $1}')
mkdir -p logs "$OUT" "$FIGS"

echo "[$(date +%H:%M:%S)] phase 1/4  generate: {$MODELS} at n=$N on$DEVICES"
python experiments/generate_zoo.py --roster hands \
  --models $MODELS --backbones $BACKBONES --n "$N" --chunk-size "$CHUNK" \
  --batch-size "$BATCH" --devices $DEVICES --out "$OUT" \
  2>&1 | tee "logs/${TAG}_generate.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "generation failed -- see logs/${TAG}_generate.log"; exit 1; }

echo "[$(date +%H:%M:%S)] phase 2/4  score: FD, P/R/D/C and CVaR in $BACKBONES"
python experiments/score_zoo.py \
  --models $MODELS --backbones $BACKBONES --taus $TAUS \
  --device "$FIRST" --out "$OUT" 2>&1 | tee "logs/${TAG}_score.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "scoring failed -- see logs/${TAG}_score.log"; exit 1; }

echo "[$(date +%H:%M:%S)] phase 3/4  tables"
python experiments/latex_zoo.py --out "$OUT" --models $MODELS --out-dir "$FIGS" \
  --ref-name '11k Hands $128^2$' 2>&1 | tee "logs/${TAG}_latex.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "tables failed -- see logs/${TAG}_latex.log"; exit 1; }

echo "[$(date +%H:%M:%S)] phase 4/4  panel: worst $PER_BLOCK vs median, DINOv2"
# One row per model: its $PER_BLOCK most anomalous beside $PER_BLOCK from the median --
# the CelebA zoo's zoo_tails_dinov2_top25.png, drawn the same way.
python experiments/panel_inversion.py --models $MODELS --select top --per-block "$PER_BLOCK" \
  --backbone dinov2 --tau 0.01 --out "$OUT" --fig-out "$FIGS" 2>&1 | tee "logs/${TAG}_panel.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "panel failed -- see logs/${TAG}_panel.log"; exit 1; }

echo "[$(date +%H:%M:%S)] done"
echo "  table    $OUT/metrics.csv  (wide: $OUT/metrics_wide.csv, inversions: $OUT/inversions.csv)"
echo "  latex    $FIGS/zoo_ranks.tex  $FIGS/zoo_metrics.tex"
echo "  panel    $FIGS/zoo_tails_dinov2_top${PER_BLOCK}.png  (drawn rows: $OUT/panel_tails_index.csv)"
