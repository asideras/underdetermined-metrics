#!/usr/bin/env bash
# Several architectures, ONE training set: generate, score, and look at the tail.
#
#   ./scripts/get_stylegan2.sh    # once -- the StyleGAN2 entries need the pickle
#   ./scripts/model_zoo.sh
#
# Three phases, deliberately separate executables:
#
#   generate_zoo.py   10k samples per model, PNGs kept, embedded in all three
#                     spaces in one pass. THE EXPENSIVE PHASE, ~4.2 h on two
#                     A6000s. Resumable: a model whose features and index are
#                     already complete is skipped, so a killed run picks up where
#                     it stopped.
#   score_zoo.py      FD, P, R, D, C, A_knn mean and A_knn CVaR at every tau, in
#                     each of the three spaces. Minutes, and re-runnable against
#                     the same features as the method changes.
#   panel_zoo.py      the DINOv2 ranking's top 1% against its top 50%, per model.
#
# WHERE THE TIME GOES (measured, batch 32, both GPUs):
#   stylegan2-psi{0.7,1,1.3}   ~1 min each
#   ddpm-celebahq  DDIM-100    ~1.7 h
#   ldm-celebahq   200 steps   ~2.4 h
#
# SMOKE TEST first -- it exercises all five samplers, both GPUs, all three
# backbones and every downstream script in about two minutes:
#
#   N=64 OUT=./output/model_zoo_smoke ./scripts/model_zoo.sh
#
set -u
cd "$(dirname "$0")/.."

# The roster. Three StyleGAN truncations are ONE checkpoint and are the
# calibration bar -- how much metric spread a single generator produces on its
# own -- so the between-architecture spread has something to be read against.
MODELS=${MODELS:-"stylegan2-psi0.7 stylegan2-psi1 stylegan2-psi1.3 ddpm-celebahq ldm-celebahq"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
N=${N:-10000}
GPUS=${GPUS:-"0 1"}
BATCH=${BATCH:-32}
# tau=1.0 is not a fifth operating point: CVaR_1 IS the mean, and it is the
# assertion that the tail columns differ by WHERE they look and not by how they
# are computed. Reported taus are 0.01 0.02 0.05 0.1.
TAUS=${TAUS:-"0.01 0.02 0.05 0.1 1.0"}
OUT=${OUT:-./output/model_zoo}
FIGS=${FIGS:-./figures}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
FIRST=$(echo $DEVICES | awk '{print $1}')
mkdir -p logs "$OUT" "$FIGS"

echo "[$(date +%H:%M:%S)] phase 1/3  generate: {$MODELS} at n=$N on$DEVICES"
python experiments/generate_zoo.py \
  --models $MODELS --backbones $BACKBONES --n "$N" \
  --batch-size "$BATCH" --devices $DEVICES --out "$OUT" \
  2>&1 | tee logs/zoo_generate.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "generation failed -- see logs/zoo_generate.log"; exit 1; }

echo "[$(date +%H:%M:%S)] phase 2/3  score: FD, P/R/D/C and CVaR in $BACKBONES"
python experiments/score_zoo.py \
  --models $MODELS --backbones $BACKBONES --taus $TAUS \
  --device "$FIRST" --out "$OUT" 2>&1 | tee logs/zoo_score.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "scoring failed -- see logs/zoo_score.log"; exit 1; }

echo "[$(date +%H:%M:%S)] phase 3/3  panel: top 1% vs top 50% of the DINOv2 ranking"
python experiments/panel_zoo.py \
  --models $MODELS --out "$OUT" --fig-out "$FIGS" 2>&1 | tee logs/zoo_panel.log

echo "[$(date +%H:%M:%S)] done"
echo "  table   $OUT/metrics.csv  (wide: $OUT/metrics_wide.csv)"
echo "  panels  $FIGS/zoo_panel_*.png  (drawn rows: $OUT/panel_index.csv)"
