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
# EARLY STOPPING. Off by default, which reproduces the original `dae` run. It
# should not be off for a new run: those checkpoints record generalisation MSE
# bottoming out at epoch 40--70 and then climbing 15--25% to epoch 200, so the
# fixed budget ships the worst-generalising point on the curve. The recipe is
#
#   TAG=dae-es VAL_FRAC=0.05 PATIENCE=20 ./scripts/train_domain_encoders.sh
#
# VAL_FRAC carves the criterion out of the REFERENCE set -- 5% of 9500 is 475
# images the optimiser never sees, against the inlier pool which must stay
# unselected-on because the experiment scores there. PATIENCE is in epochs, and
# the validation slice is evaluated every epoch. Use a NEW TAG: retraining in
# place would invalidate the caches built from the old weights and would leave
# nothing to compare the fixed-budget run against.
VAL_FRAC=${VAL_FRAC:-0}
PATIENCE=${PATIENCE:-0}
GPUS=${GPUS:-"0 1"}
SLOTS=${SLOTS:-2}         # concurrent jobs per GPU -- see scripts/_fanout.sh
CKPT=${CKPT:-./checkpoints}
EXTRA=${EXTRA:-}

run_job () {   # $1 = device, $2 = scenario
  python experiments/train_domain_encoder.py --scenario "$2" --tag "$TAG" \
    --n "$N" --seed "$SEED" --epochs "$EPOCHS" --latent "$LATENT" \
    --holdout "$HOLDOUT" --val-frac "$VAL_FRAC" --early-stop-patience "$PATIENCE" \
    --device "$1" --ckpt-dir "$CKPT" $EXTRA
}

mkdir -p "$CKPT" logs
echo "[$(date +%H:%M:%S)] n=$N tag=$TAG epochs=$EPOCHS holdout=$HOLDOUT "\
     "val_frac=$VAL_FRAC patience=$PATIENCE -> $CKPT"
fanout "$GPUS" "$SLOTS" "logs/train_$TAG" $SCENARIOS
echo "[$(date +%H:%M:%S)] done"
ls -la "$CKPT/$TAG" 2>/dev/null
