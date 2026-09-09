#!/usr/bin/env bash
# The rare-defect half of the pair: mix psi_bad samples into a psi_clean set at
# a controlled rate and ask which metric notices.
#
#   ./scripts/get_stylegan2.sh       # once
#   ./scripts/truncation_sweep.sh    # PREREQUISITE, not an optional cross-check:
#                                    # its psi_clean and psi_bad rows ARE this
#                                    # experiment's alpha=0 and alpha=1 endpoints
#   ./scripts/truncation_mixture.sh
#
# Two generation passes total, whatever |alpha| is. A_knn(x) and the features of
# x depend on x and the FIXED reference set alone, so a cell is a
# slice-and-concatenate of the two endpoint pools -- the same identity the
# (alpha, delta) grid rests on. The pools are cached under $TAILGEN_CACHE keyed
# by (pkl, psi, seed0, n, backbone), so a second run is seconds.
#
# EVERY knob below is pinned to the psi sweep's. They are meant to be read on one
# figure, so they must share the reference set, the reference tail, the backbone,
# the scorer, k, the taus, the seed list and n -- and CHECK A proves it by
# requiring alpha=0 and alpha=1 to reproduce two rows of the sweep's CSV to
# round-off. It is a hard error, not a warning.
set -u
cd "$(dirname "$0")/.."

# sweep_grid.py's DEFAULT_ALPHAS exactly, plus 1.0 for CHECK A's second endpoint.
# The same axis as the (alpha, delta) grid, because these results are read
# against it.
ALPHAS=${ALPHAS:-"0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.1 1.0"}
PSI_CLEAN=${PSI_CLEAN:-0.7}
PSI_BAD=${PSI_BAD:-1.5}
N=${N:-9500}
GPUS=${GPUS:-"0 1"}
TAU=${TAU:-0.10}
OUT=${OUT:-./output/truncation_mixture}
SWEEP=${SWEEP:-./output/truncation}
FIGS=${FIGS:-./figures}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
mkdir -p logs "$OUT" "$FIGS"

echo "[$(date +%H:%M:%S)] alpha in {$ALPHAS}, psi $PSI_CLEAN -> $PSI_BAD, n=$N"
python experiments/truncation_mixture.py \
  --alphas $ALPHAS --psi-clean "$PSI_CLEAN" --psi-bad "$PSI_BAD" \
  --n "$N" --tau "$TAU" --devices $DEVICES \
  --sweep-in "$SWEEP" --out "$OUT" --fig-out "$FIGS" 2>&1 | tee logs/truncation_mixture.log
echo "[$(date +%H:%M:%S)] done -> $OUT, $FIGS/truncation_global_vs_rare.png"
