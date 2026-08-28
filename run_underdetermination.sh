#!/usr/bin/env bash
# Underdetermination experiment, end to end. Built to be run under tmux:
#
#   tmux new -s under
#   ./run_underdetermination.sh --n 10000 --alphas "0 0.01 0.02 0.05 0.1 0.2" --deltas "0 1 2 4 8 16"
#   # detach with Ctrl-b d, reattach with: tmux attach -t under
#
# Stages, in order:
#   1. figures/   original -> degraded strips, so the degradation can be checked
#                 BEFORE spending GPU hours on it
#   2. the sweep  one grid per scenario, sharded across the visible GPUs
#   3. the plots  iso-contours + iso_pairs.csv, from the CSVs alone
set -euo pipefail

N=10000
ALPHAS="0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.1"
DELTAS="0 0.5 1 1.5 2 2.5 3 3.5 4 4.5 5"
SCENARIOS="A B C"
OUT="./output/underdetermination"
FIGS="./figures"
GPUS=""
N_EXAMPLES=4
EXTRA=""
SKIP_FIGURES=0
FIGURES_ONLY=0

usage() {
  cat <<EOF
usage: $(basename "$0") [options]

  --n N                 samples in Pr and in every Pg          (default: $N)
  --alphas "..."        contamination ratios, space separated  (default: $ALPHAS)
  --deltas "..."        degradation levels, mean warp displacement as % of
                        image width -- resolution independent  (default: $DELTAS)
  --scenarios "..."     which scenarios to run                 (default: $SCENARIOS)
  --gpus "0 1"          GPU indices to shard over              (default: all visible)
  --n-examples K        images per degradation figure          (default: $N_EXAMPLES)
  --out DIR             CSVs and plots                         (default: $OUT)
  --figures DIR         degradation example figures            (default: $FIGS)
  --skip-figures        go straight to the sweep
  --figures-only        render the figures and stop
  --                    everything after is passed to the sweep verbatim
EOF
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --n)            N="$2"; shift 2 ;;
    --alphas)       ALPHAS="$2"; shift 2 ;;
    --deltas)       DELTAS="$2"; shift 2 ;;
    --scenarios)    SCENARIOS="$2"; shift 2 ;;
    --gpus)         GPUS="$2"; shift 2 ;;
    --n-examples)   N_EXAMPLES="$2"; shift 2 ;;
    --out)          OUT="$2"; shift 2 ;;
    --figures)      FIGS="$2"; shift 2 ;;
    --skip-figures) SKIP_FIGURES=1; shift ;;
    --figures-only) FIGURES_ONLY=1; shift ;;
    --)             shift; EXTRA="$*"; break ;;
    -h|--help)      usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
done

cd "$(dirname "$(readlink -f "$0")")"
mkdir -p "$OUT" "$FIGS"
LOG="$OUT/run.log"

GPU_ARG=""
[[ -n "$GPUS" ]] && GPU_ARG="--gpus $GPUS"

{
  echo "=============================================================="
  echo "underdetermination  $(date -Is)"
  echo "  n=$N"
  echo "  alphas=$ALPHAS"
  echo "  deltas=$DELTAS  (% of image width, resolution independent)"
  echo "  scenarios=$SCENARIOS   gpus=${GPUS:-all}"
  echo "  out=$OUT  figures=$FIGS"
  echo "=============================================================="
} | tee -a "$LOG"

if [[ $SKIP_FIGURES -eq 0 ]]; then
  echo "[1/3] degradation examples -> $FIGS" | tee -a "$LOG"
  python -u experiments/degradation_examples.py \
      --scenarios $SCENARIOS --deltas $DELTAS \
      --n_examples "$N_EXAMPLES" --out "$FIGS" 2>&1 | tee -a "$LOG"
fi

if [[ $FIGURES_ONLY -eq 1 ]]; then
  echo "figures only -- stopping. Check $FIGS, then rerun with --skip-figures." | tee -a "$LOG"
  exit 0
fi

echo "[2/3] sweep -> $OUT" | tee -a "$LOG"
# shellcheck disable=SC2086
python -u experiments/underdetermination.py \
    --scenarios $SCENARIOS --n "$N" --alphas $ALPHAS --deltas $DELTAS \
    --out "$OUT" $GPU_ARG $EXTRA 2>&1 | tee -a "$LOG"

echo "[3/3] plots -> $OUT" | tee -a "$LOG"
python -u experiments/plot_underdetermination.py --in "$OUT" 2>&1 | tee -a "$LOG"

echo "done $(date -Is) -> $OUT" | tee -a "$LOG"
