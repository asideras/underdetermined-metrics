#!/usr/bin/env bash
# Evaluate the 5000-image hands roster: generate 10k per model, score, draw.
# Detached:  setsid -f nohup bash scripts/hands5k_eval.sh > logs/hands5k_eval.log 2>&1 < /dev/null
#
# SCHEDULING. The ADM is fp32 at 500 respaced steps (~47 GPU-hours), so it starts on
# GPU1 as soon as the LDM's own generation frees it, and takes BOTH GPUs once StyleGAN2
# stops training. generate_zoo writes one finished feature file per chunk and skips
# chunks already on disk, so killing the single-GPU run and relaunching it across two
# devices costs at most one chunk -- which is what makes the handover safe.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-output/model_zoo_hands5k}
FIGS=${FIGS:-figures/hands5k}
N=${N:-10000}
MODELS="stylegan2-hands5k-psi0.7 stylegan2-hands5k-psi1 ldm-hands5k adm-hands128"
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
# setsid: the run gets its own process group, so the handover below can kill the parent
# AND its spawned per-device workers together. generate_zoo spawns workers as separate
# processes; killing only the parent orphans them and they keep holding the GPU.
adm_cmd() { setsid python experiments/generate_zoo.py --roster hands5k --models adm-hands128 \
  --n "$N" --batch-size 32 --chunk-size 250 --devices "$@" --out "$OUT"; }

log "waiting for the LDM generation to free GPU1"
while pgrep -f "[g]enerate_zoo.py --roster hands5k --models ldm-hands5k" >/dev/null; do sleep 60; done
log "LDM generation done"

log "ADM sampling starts on GPU1 alone (fp32, 500 steps)"
adm_cmd cuda:1 > logs/hands5k_generate_adm.log 2>&1 &
ADM_PID=$!
log "waiting for StyleGAN2 training to finish"
while pgrep -f "[s]tylegan3/train.py --outdir=.*stylegan2_5k" >/dev/null; do sleep 60; done
grep -q "^Exiting" logs/train_hands5k_stylegan2.log || fail "StyleGAN2 did not finish"
RUN=$(ls -d checkpoints/hands/stylegan2_5k/*/ | tail -1)
BEST=$(python - "$RUN" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(os.path.join(sys.argv[1], "metric-fid50k_full.jsonl"))]
rows = [r for r in rows if not r["snapshot_pkl"].endswith("-000000.pkl")]
b = min(rows, key=lambda r: r["results"]["fid50k_full"])
print(b["snapshot_pkl"], b["results"]["fid50k_full"])
PY
) || fail "reading StyleGAN2 FID log"
PKL=${BEST%% *}
ln -sfn "$(basename "$RUN")/$PKL" checkpoints/hands/stylegan2_5k/best.pkl
echo "$BEST" > checkpoints/hands/stylegan2_5k/best.txt
log "StyleGAN2 best snapshot: $BEST"

log "handing the ADM both GPUs (finished chunks are skipped)"
ADM_PGID=$(ps -o pgid= -p $ADM_PID 2>/dev/null | tr -d " ")
[ -n "${ADM_PGID:-}" ] && kill -TERM -"$ADM_PGID" 2>/dev/null ; sleep 30
python experiments/generate_zoo.py --roster hands5k --models stylegan2-hands5k-psi0.7 \
  stylegan2-hands5k-psi1 --n "$N" --batch-size 32 --devices cuda:0 --out "$OUT" \
  >> logs/hands5k_generate_stylegan.log 2>&1 || fail "StyleGAN2 generation"
log "StyleGAN2 samples done"
adm_cmd cuda:0 cuda:1 >> logs/hands5k_generate_adm.log 2>&1 || fail "ADM generation"
log "ADM samples done"

log "scoring all four models"
python experiments/score_zoo.py --models $MODELS --out "$OUT" --device cuda:0 \
  > logs/hands5k_score.log 2>&1 || fail "scoring"
for m in $MODELS; do
  python experiments/sample_grid.py --out "$OUT" --models "$m" --n 100 --cols 10
  python experiments/sample_grid.py --out "$OUT" --models "$m" --n 225 --cols 15
done
python experiments/panel_inversion.py --models $MODELS --select top --per-block 100 --cols 10 \
  --backbone dinov2 --tau 0.01 --out "$OUT" --fig-out "$FIGS" >> logs/hands5k_panel.log 2>&1
log "DONE -- $OUT (metrics.csv, grids/), $FIGS"
