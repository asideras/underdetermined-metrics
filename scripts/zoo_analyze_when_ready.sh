#!/usr/bin/env bash
# Score and draw the zoo AS SOON AS each generator's features land, unattended.
#
# WHY THIS IS A SEPARATE, DETACHED SCRIPT. Generation is ~2.6 h for the LDM and
# ~32 h for the DDPM, and the StyleGAN-vs-LDM result does not depend on the DDPM
# at all. Waiting for the whole roster before scoring anything would leave the
# machine idle-but-busy for a day with nothing to look at. So this polls for the
# finished feature files and runs the analysis in two passes:
#
#   pass 1  9 StyleGAN psi + LDM   the moment the LDM lands   (~2.6 h from start)
#   pass 2  all 11, DDPM included  the moment the DDPM lands   (~35 h from start)
#
# Pass 1's outputs are COPIED ASIDE before pass 2 overwrites them, so the
# StyleGAN-vs-LDM table survives as its own artifact rather than being silently
# replaced by the fuller one.
#
# It polls on the FINISHED artifacts -- the stitched feature file at the right
# row count and an index of the same length -- not on a process being alive, so
# it is correct whether generation is still running, already done, or was
# restarted in between.
#
#   nohup setsid ./scripts/zoo_analyze_when_ready.sh &
#
set -u
cd "$(dirname "$0")/.."

N=${N:-10000}
OUT=${OUT:-./output/model_zoo}
FIGS=${FIGS:-./figures}
DEV=${DEV:-cuda:0}
TAUS=${TAUS:-"0.01 0.02 0.05 0.1 1.0"}
SG="stylegan2-psi0.5 stylegan2-psi0.6 stylegan2-psi0.7 stylegan2-psi0.8 stylegan2-psi0.9 stylegan2-psi1 stylegan2-psi1.1 stylegan2-psi1.2 stylegan2-psi1.3"

ready () {  # ready <model> -- all three backbones stitched at N rows, index at N rows
  local m=$1 be
  [ -f "$OUT/index_$m.csv" ] || return 1
  [ "$(( $(wc -l < "$OUT/index_$m.csv") - 1 ))" -eq "$N" ] || return 1
  for be in inception clip dinov2; do
    python - "$OUT/features/${m}_${be}.npy" "$N" <<'PY' || return 1
import sys, numpy as np, os
p, n = sys.argv[1], int(sys.argv[2])
sys.exit(0 if os.path.exists(p) and len(np.load(p, mmap_mode="r")) == n else 1)
PY
  done
  return 0
}

analyse () {  # analyse <tag> <models...>
  local tag=$1; shift
  echo "[analyse] $(date +%H:%M:%S) pass '$tag' over: $*"
  python experiments/score_zoo.py --models "$@" --taus $TAUS \
    --device "$DEV" --out "$OUT" >> logs/zoo_score_$tag.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[analyse] score FAILED rc=$rc (logs/zoo_score_$tag.log)"; return 1; fi
  python experiments/panel_zoo.py --models "$@" --out "$OUT" --fig-out "$FIGS" \
    >> logs/zoo_panel_$tag.log 2>&1
  echo "[analyse] $(date +%H:%M:%S) pass '$tag' done"
}

echo "[analyse] $(date +%H:%M:%S) waiting for LDM features (n=$N)"
until ready ldm-celebahq; do sleep 120; done
analyse stylegan_ldm $SG ldm-celebahq
# Preserve pass 1 before the fuller table overwrites it.
for f in metrics metrics_wide inversions; do
  [ -f "$OUT/$f.csv" ] && cp "$OUT/$f.csv" "$OUT/${f}_stylegan_ldm.csv"
done
echo "[analyse] StyleGAN-vs-LDM results in $OUT/{metrics,inversions}_stylegan_ldm.csv"

echo "[analyse] $(date +%H:%M:%S) waiting for DDPM features (n=$N)"
until ready ddpm-celebahq; do sleep 300; done
analyse full $SG ldm-celebahq ddpm-celebahq
echo "[analyse] $(date +%H:%M:%S) ALL DONE -> $OUT/metrics.csv, $OUT/inversions.csv, $FIGS/zoo_panel_*.png"
