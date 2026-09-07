#!/usr/bin/env bash
# Stage 0: one feature extractor per scenario, fitted on that scenario's OWN
# reference set. The reference set is the domain; nothing from the anomaly pool
# or the inlier pool is ever seen.
#
#   tmux new -s dae
#   ./scripts/train_domain_encoders.sh
#
# Then build the caches for the new backbone and run the experiment:
#   BACKBONES=dae ./scripts/build_caches.sh
#   ./scripts/domain_2x2.sh
set -u
cd "$(dirname "$0")/.."
source scripts/_fanout.sh

N=${N:-9500}
# Every scenario in the registry. The attribute-* pair are the targets -- the
# rows that are flat in all three pretrained spaces -- and the other three are
# controls that must NOT get worse: an extractor that bought the attribute rows
# at the price of the cases that already worked would not be a result. Training
# is minutes per scenario, so there is no reason to run a subset.
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
TAG=${TAG:-dae}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-200}
LATENT=${LATENT:-256}
HOLDOUT=${HOLDOUT:-0}     # see --holdout: the calibration escape hatch
GPUS=${GPUS:-"0 1"}
SLOTS=${SLOTS:-2}         # concurrent jobs per GPU -- see scripts/_fanout.sh
CKPT=${CKPT:-./checkpoints}
EXTRA=${EXTRA:-}

run_job () {   # $1 = device, $2 = scenario
  python experiments/train_domain_encoder.py --scenario "$2" --tag "$TAG" \
    --n "$N" --seed "$SEED" --epochs "$EPOCHS" --latent "$LATENT" \
    --holdout "$HOLDOUT" --device "$1" --ckpt-dir "$CKPT" $EXTRA
}

mkdir -p "$CKPT" logs
echo "[$(date +%H:%M:%S)] n=$N tag=$TAG epochs=$EPOCHS holdout=$HOLDOUT -> $CKPT"
fanout "$GPUS" "$SLOTS" "logs/train_$TAG" $SCENARIOS
echo "[$(date +%H:%M:%S)] done"
ls -la "$CKPT/$TAG" 2>/dev/null
