#!/usr/bin/env bash
# The truncation sweep on a real StyleGAN2, end to end: generate, embed, score,
# write the CSVs, draw both figures.
#
#   ./scripts/get_stylegan2.sh      # once
#   ./scripts/truncation_sweep.sh
#
# ONE process, not a fan-out of independent runs. The psi values are
# independent passes over the SAME seeds, so they are dealt round-robin over the
# GPUs inside the script -- the same lane pattern scripts/_fanout.sh uses -- and
# the features come back to one parent that scores them together. They cannot be
# separate processes writing separate files: the calibration denominator is the
# reference set's tail and every psi must divide by the same one.
#
# Nothing here is cached. ~6 GPU-minutes for the default sweep, most of it
# generating and embedding 10 x 9500 samples, and re-running reproduces the
# figures from the seed list alone.
set -u
cd "$(dirname "$0")/.."

# 0.7 to 1.6 in uniform steps of 0.1. The axis MUST cross psi = 1: FID has a minimum
# there, so a sweep bounded at 1 sees only the left branch and comes back
# monotone -- and the whole result is that FID turns while the tail metric does
# not, so FID takes the same value twice for sample sets the tail separates.
# The step is uniform rather than dense near the minimum: the turn is what is
# being shown, and a spacing chosen around it would be a spacing chosen to
# flatter it.
PSIS=${PSIS:-"0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6"}
N=${N:-9500}
GPUS=${GPUS:-"0 1"}
TAU=${TAU:-0.10}
# How close two FIDs must be to count as indistinguishable, as a PERCENTAGE of
# FID's range across the sweep -- the rule that picks the panel's pair (largest
# tail gap among pairs FID cannot separate). It is a function of the AXIS
# SPACING, not of the result: 10 psi values matched in FID only to ~3% of range,
# where a 25-point axis reaches 0.1%. Tighten it if you add psi values.
PAIR_TOL=${PAIR_TOL:-5}
OUT=${OUT:-./output/truncation}
FIGS=${FIGS:-./figures}

DEVICES=""; for g in $GPUS; do DEVICES="$DEVICES cuda:$g"; done
mkdir -p logs "$OUT" "$FIGS"

echo "[$(date +%H:%M:%S)] psi in {$PSIS}, n=$N, devices:$DEVICES"
python experiments/truncation_sweep.py \
  --psis $PSIS --n "$N" --tau "$TAU" --devices $DEVICES --per-quantile 4 \
  --pair-tol "$PAIR_TOL" --out "$OUT" --fig-out "$FIGS" 2>&1 | tee logs/truncation_sweep.log
echo "[$(date +%H:%M:%S)] done -> $OUT, $FIGS/truncation_{curves,panel}.png"
