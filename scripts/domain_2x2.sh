#!/usr/bin/env bash
# THE DOMAIN-EXTRACTOR EXPERIMENT, end to end.
#
# The claim under test: in-support anomalies (attribute-bald, attribute-glasses)
# that stay flat under every pretrained extractor become detectable when the
# extractor is fitted on the reference set, while ood-faces stays vertical.
#
# NOTHING BUT THE FEATURES CHANGES. The scorer, the aggregators, the tau list,
# the grid and the calibration are the ones aggregation_2x2.py already uses;
# --backbone selects a different cache and nothing else.
#
#   ./scripts/train_domain_encoders.sh     # stage 0, first
#   ./scripts/domain_2x2.sh
#
# BOTH read-outs have to move for the result to hold. A contour that steepens
# while ad_separability stays at chance would mean the geometry changed in a way
# that happens to flatter k-NN, not that the anomaly became readable.
#
# Every stage is per-scenario and independent, so every stage is fanned out over
# the GPUs -- see scripts/_fanout.sh.
set -eu
cd "$(dirname "$0")/.."
source scripts/_fanout.sh

N=${N:-9500}
TAG=${TAG:-dae}
SEED=${SEED:-0}
ALPHA=${ALPHA:-0.1}
TAU=${TAU:-0.10}
MAX_ALPHA=${MAX_ALPHA:-0.2}     # the AD probe needs anomalies the test pool never sees
# Every scenario. attribute-bald and attribute-glasses are the targets; the
# other three are controls that must not move the wrong way -- ood-faces in
# particular has to stay vertical, or the new features bought the attribute rows
# by damaging the case that already worked.
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
METRICS=${METRICS:-"fd prdc"}
GPUS=${GPUS:-"0 1"}
SLOTS=${SLOTS:-2}
CACHE=${CACHE:-./cache}
CKPT=${CKPT:-./checkpoints}
GRID=${GRID:-./output/underdetermination}
AGG_OUT=${AGG_OUT:-./output/aggregation_2x2_$TAG}
AD_OUT=${AD_OUT:-./output/ad_separability}
FIGS=${FIGS:-./figures}
SKIP_CACHE=${SKIP_CACHE:-0}
# The AD battery is sklearn on the CPU, and five of them at once would each grab
# every core. Divided rather than left to fight: BLAS oversubscription is slower
# than the serial run it replaced.
NLANE=$(( $(echo $GPUS | wc -w) * SLOTS ))
THREADS=${THREADS:-$(( $(nproc) / NLANE ))}

mkdir -p "$AGG_OUT" "$AD_OUT" "$AD_OUT/_parts" "$FIGS" logs

# ---- stage 1: image -> feature, for the new backbone only ------------------
if [ "$SKIP_CACHE" != "1" ]; then
  echo "[$(date +%H:%M:%S)] === caches ==="
  BACKBONES="$TAG" SCENARIOS="$SCENARIOS" N="$N" SEED="$SEED" GPUS="$GPUS" \
    SLOTS="$SLOTS" MAX_ALPHA="$MAX_ALPHA" CACHE="$CACHE" CKPT="$CKPT" \
    ./scripts/build_caches.sh
fi

# ---- FD for the new space. aggregation_2x2.py JOINS this column rather than
# recomputing it, so the FD contours in the 2x2 and in the underdetermination
# figure are one set of numbers by construction.
echo "[$(date +%H:%M:%S)] === sweep ==="
run_job () {   # $1 = device, $2 = scenario
  python experiments/sweep_grid.py --scenario "$2" --backbone "$TAG" --n "$N" \
    --seed "$SEED" --metrics $METRICS --device "$1" --cache-dir "$CACHE" \
    --out "$GRID/_$TAG"
}
fanout "$GPUS" "$SLOTS" "logs/sweep_$TAG" $SCENARIOS

# Fold the new backbone's columns into the shared grid WITHOUT touching the ones
# already there -- sweep_grid.py writes a whole file per backbone, so a naive run
# into $GRID would drop clip, inception and dinov2 on the floor.
python experiments/merge_backbone_grid.py --grid "$GRID" --tag "$TAG" \
  --scenarios $SCENARIOS


# ---- read-out 1: is the anomaly readable at all in the new space? ----------
# BEFORE the 2x2, deliberately. This script runs under `set -e`, the 2x2 ends in
# a hard calibration assertion that a domain-trained encoder can legitimately
# trip, and this study depends on none of it -- it calibrates nothing and holds
# nothing back. Running it first means a fired CHECK 4 costs the 2x2 and not both
# read-outs.
# CPU-bound, but per-scenario independent, so it fans out the same way; each
# lane writes its own CSV and they are concatenated afterwards.
echo "[$(date +%H:%M:%S)] === separability ==="
run_job () {   # $1 = device (unused: sklearn), $2 = scenario
  OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  python experiments/ad_separability.py --backbones "$TAG" --scenarios "$2" \
    --n "$N" --seed "$SEED" --alpha "$ALPHA" --cache-dir "$CACHE" \
    --out "$AD_OUT/_parts" --csv-name "ad_${TAG}_$2.csv"
}
fanout "$GPUS" "$SLOTS" "logs/ad_$TAG" $SCENARIOS

python - "$AD_OUT" "$TAG" "$SCENARIOS" <<'PY'
import os, sys, pandas as pd
out, tag, scenarios = sys.argv[1], sys.argv[2], sys.argv[3].split()
parts = [pd.read_csv(os.path.join(out, "_parts", f"ad_{tag}_{sc}.csv"),
                     float_precision="round_trip") for sc in scenarios]
df = pd.concat(parts, ignore_index=True)
dst = os.path.join(out, f"ad_{tag}.csv")
df.to_csv(dst, index=False)
print(f"  {dst}  {len(df)} rows, {df.scenario.nunique()} scenarios, "
      f"{df.scorer.nunique()} scorers")
PY

# Redraw the diagnostic panel from the CONCATENATED csv -- the per-scenario runs
# each drew one from their own slice, which is a fifth of the figure.
python experiments/ad_separability.py --plot-only "$AD_OUT/ad_$TAG.csv" --out "$AD_OUT"
python experiments/plot_ad_separability_main.py \
  --csv "$AD_OUT/ad_$TAG.csv" --backbone "$TAG" --scenarios $SCENARIOS \
  --out "$FIGS/ad_separability_$TAG.png"

# ---- read-out 2: the 2x2, unchanged ----------------------------------------
# One process per scenario: aggregation_2x2.py writes grid_<scenario>.csv, so
# concurrent scenarios touch disjoint files.
echo "[$(date +%H:%M:%S)] === 2x2 ==="
run_job () {   # $1 = device, $2 = scenario
  python experiments/aggregation_2x2.py --backbone "$TAG" --scenarios "$2" \
    --n "$N" --seed "$SEED" --cache-dir "$CACHE" --grid-in "$GRID" \
    --out "$AGG_OUT" --device "$1"
}
fanout "$GPUS" "$SLOTS" "logs/agg_$TAG" $SCENARIOS

python experiments/plot_aggregation_2x2.py --in "$AGG_OUT" --out "$FIGS" \
  --backbone "$TAG" --scenarios $SCENARIOS --tau "$TAU" --suffix "_$TAG"

echo "[$(date +%H:%M:%S)] === done ==="
echo "  $FIGS/aggregation_2x2_$TAG.png   $FIGS/aggregation_tau_$TAG.png"
echo "  $FIGS/ad_separability_$TAG.png"
echo "  $AGG_OUT/slope_table_$TAG.csv"
