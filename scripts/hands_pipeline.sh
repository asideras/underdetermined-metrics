#!/usr/bin/env bash
# Unattended remainder of the hands zoo: finish training, pick the StyleGAN2 snapshot,
# evaluate. Meant to run DETACHED, so nothing depends on a Claude session, an SSH
# connection or a laptop staying open:
#
#   setsid -f nohup bash scripts/hands_pipeline.sh > logs/hands_pipeline.log 2>&1 < /dev/null
#
# It picks up training that is ALREADY RUNNING (started by scripts/train_hands.sh) by
# waiting on the processes by command line, rather than starting its own copies:
#
#   1. wait for StyleGAN2 (GPU0) to exit; require its final "Exiting..."
#   2. train the LDM on GPU0 -- the second half of train_hands.sh's gpu0 lane
#   3. wait for the DDPM (GPU1) to exit; require its final save
#   4. link the lowest-fid50k_full snapshot (excluding the untrained kimg-0 one) as
#      checkpoints/hands/stylegan2/best.pkl, recorded in best.txt
#   5. scripts/model_zoo_hands.sh: generate 10K per model, embed, score, table, panel
#
# Any failed check stops the pipeline BEFORE evaluation, with the reason in the log.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-checkpoints/hands}
STEPS=${STEPS:-150000}
HOURS=${HOURS:-15}

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
# Bracketed first letter: the pattern then never matches this script's own pgrep.
wait_for() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }

log "waiting for StyleGAN2 on GPU0"
wait_for "[s]tylegan3/train.py --outdir=$PWD/$OUT/stylegan2"
RUN=$(ls -d "$OUT"/stylegan2/*/ 2>/dev/null | tail -1)
[ -n "$RUN" ] || fail "no StyleGAN2 run directory under $OUT/stylegan2"
grep -q "^Exiting" logs/train_hands_stylegan2.log || fail "StyleGAN2 did not finish (no 'Exiting...' in logs/train_hands_stylegan2.log)"
log "StyleGAN2 finished: $RUN"

if grep -q "saved step $STEPS\|wall-clock cap" logs/train_hands_ldm.log 2>/dev/null; then
  log "LDM already trained, skipping"
else
  log "training LDM on GPU0"
  python experiments/train_diffusion.py --space latent --out "$OUT/ldm" --device cuda:0 \
      --steps "$STEPS" --hours "$HOURS" --save-every 10000 \
      > logs/train_hands_ldm.log 2>&1 || fail "LDM training exited non-zero (logs/train_hands_ldm.log)"
  log "LDM finished"
fi

log "waiting for DDPM on GPU1"
wait_for "[t]rain_diffusion.py --space pixel --out $OUT/ddpm"
grep -q "Traceback" logs/train_hands_ddpm.log && fail "DDPM training crashed (logs/train_hands_ddpm.log)"
grep -q "saved step $STEPS\|wall-clock cap" logs/train_hands_ddpm.log || fail "DDPM did not reach its final save"
log "DDPM finished: $(grep 'saved step' logs/train_hands_ddpm.log | tail -1)"

BEST=$(python - "$RUN" <<'EOF'
import json, os, sys
run = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(run, "metric-fid50k_full.jsonl"))]
rows = [r for r in rows if not r["snapshot_pkl"].endswith("-000000.pkl")]
best = min(rows, key=lambda r: r["results"]["fid50k_full"])
print(best["snapshot_pkl"], best["results"]["fid50k_full"])
EOF
) || fail "could not read $RUN/metric-fid50k_full.jsonl"
PKL=${BEST%% *}
[ -f "$RUN/$PKL" ] || fail "best snapshot $RUN/$PKL missing"
ln -sfn "$(basename "$RUN")/$PKL" "$OUT/stylegan2/best.pkl"
echo "$BEST  (lowest fid50k_full vs the 1K training set, kimg-0 snapshot excluded)" > "$OUT/stylegan2/best.txt"
log "StyleGAN2 best snapshot: $BEST"

log "evaluating: scripts/model_zoo_hands.sh"
./scripts/model_zoo_hands.sh || fail "evaluation failed (logs/model_zoo_hands_*.log)"
log "DONE -- output/model_zoo_hands, figures/hands"
