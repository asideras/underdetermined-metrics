#!/usr/bin/env bash
# STAGE 06 -- THE RANKING INVERSION. Several architectures, ONE training set:
# generate, score, and look at the tail.
#
#   ./scripts/00_prereqs.sh     # prerequisite: the StyleGAN2 pickle
#   ./scripts/06_celeba_zoo.sh
#
# THE RESULT: precision / density / coverage / FD -- and the MEAN of the very
# same per-sample score -- rank StyleGAN2 above the DDPM, while CVaR at tau=0.01
# ranks the DDPM above StyleGAN2. The panel is what makes that mean something:
# both models, worst block beside median block, one page and one scale.
#
# ROSTER. Two StyleGAN truncations are ONE checkpoint and are the calibration bar
# -- how much metric spread a single generator produces on its own -- so the
# between-architecture spread has something to be read against.
#
# WHERE THE TIME GOES (measured, batch 32, both GPUs):
#   stylegan2-psi{0.7,1}   ~1 min each
#   ddpm-celebahq  DDIM-100    ~1.7 h
#   ldm-celebahq   200 steps   ~2.4 h
# Generation is resumable: a model whose features and index are already complete
# is skipped by generate_zoo.py itself.
#
# SMOKE TEST -- all samplers, both GPUs, all three backbones, every downstream
# script, in about two minutes:
#
#   N=64 STAGE=06_celeba_zoo_smoke ./scripts/06_celeba_zoo.sh
#
# PRODUCES, all under output/06_celeba_zoo/
#   scores_table.{csv,tex}       APPENDIX TABLE: every metric in every space
#   ranking_table.{csv,tex}      MAIN TABLE: the same scores as ranks
#   metrics.csv                  everything scoring produced, unfiltered
#   images/, features/, scores/  the exact pixels embedded, and their embeddings
#   zoo_tails_dinov2_top25.png   the paper's inversion panel
source "$(dirname "$0")/_lib.sh"

MODELS=${MODELS:-"stylegan2-psi0.7 stylegan2-psi1 ddpm-celebahq ldm-celebahq"}
# The panel draws the three architectures; the second StyleGAN truncation is a
# calibration row in the table, not a row of images.
PANEL_MODELS=${PANEL_MODELS:-"stylegan2-psi1 ddpm-celebahq ldm-celebahq"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
N=${N:-10000}
GPUS=${GPUS:-"0 1"}
BATCH=${BATCH:-32}
# tau=1.0 is not a fifth operating point: CVaR_1 IS the mean, and it is the
# assertion that the tail columns differ by WHERE they look and not by how they
# are computed. Reported taus are 0.01 0.02 0.05 0.1.
TAUS=${TAUS:-"0.01 0.02 0.05 0.1 1.0"}
PER_BLOCK=${PER_BLOCK:-25}
OUT=${OUT:-$OUT_DIR}
FIGS=${FIGS:-$OUT_DIR}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
FIRST=$(echo $DEVICES | awk '{print $1}')

banner "STAGE 06  the CelebA-HQ model zoo"

need vendor/stylegan3 "./scripts/00_prereqs.sh"
need checkpoints/stylegan2/stylegan2-celebahq-256x256.pkl "./scripts/00_prereqs.sh"

log "phase 1/4  generate {$MODELS} at n=$N on$DEVICES"
python tailgen/experiments/generate_zoo.py \
    --models $MODELS --backbones $BACKBONES --n "$N" \
    --batch-size "$BATCH" --devices $DEVICES --out "$OUT" \
    2>&1 | tee "$LOG_DIR/generate.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "generation ($LOG_DIR/generate.log)"

log "phase 2/4  score: FD, P/R/D/C and CVaR in $BACKBONES"
if have "$OUT/metrics.csv"; then
    skip "scoring"
else
    python tailgen/experiments/score_zoo.py \
        --models $MODELS --backbones $BACKBONES --taus $TAUS \
        --device "$FIRST" --out "$OUT" 2>&1 | tee "$LOG_DIR/score.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail "scoring ($LOG_DIR/score.log)"
fi

# The paper's figure. panel_zoo.py draws one model at a time, which is the right
# figure for "what is this generator's tail made of" and the WRONG one for an
# inversion -- that is a claim about two models, so they go on one page at one
# scale. Both blocks are deterministic slices of the per-sample ranking the table
# aggregates, so nothing here is selected; every drawn row lands in
# panel_tails_index.csv.
log "phase 3/4  inversion panel: worst $PER_BLOCK vs median, DINOv2"
python tailgen/experiments/panel_inversion.py \
    --models $PANEL_MODELS --select top --per-block "$PER_BLOCK" \
    --backbone dinov2 --tau 0.01 --out "$OUT" --fig-out "$FIGS" \
    2>&1 | tee "$LOG_DIR/panel.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "panel ($LOG_DIR/panel.log)"

# THE PAPER'S TWO TABLES, in order: the appendix's raw scores, then the main
# text's ranks READ BACK FROM THAT CSV. Nothing is measured twice, so the two
# tables cannot disagree about what was measured.
log "phase 4/4  tables"
python tailgen/experiments/zoo_scores_table.py --in "$OUT" --models $MODELS \
    || fail "zoo_scores_table"
python tailgen/experiments/zoo_ranking_table.py --in "$OUT" --models $MODELS \
    --tau 0.01 || fail "zoo_ranking_table"

produced "$OUT/ranking_table.csv" "$OUT/ranking_table.tex" \
         "$OUT/scores_table.csv" "$OUT/scores_table.tex" "$OUT/metrics.csv" \
         "$OUT/panel_tails_index.csv" \
         "$FIGS/zoo_tails_dinov2_top${PER_BLOCK}.png"
summary
