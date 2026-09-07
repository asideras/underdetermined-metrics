#!/usr/bin/env bash
# Feature caches for every (scenario, backbone). Build ONCE, sweep forever:
# cache_features.py pays the image->feature cost, after which experiments/sweep_grid.py
# scores a whole 121-cell grid in seconds for any metric.
#
#   tmux new -s cache
#   ./scripts/build_caches.sh
#
# n is uniform across scenarios so the grids are comparable; 9500 is the cap,
# set by attribute-bald (Pr and the inlier pool are disjoint halves of 19010).
# Caches already on disk at this n are skipped, so this is safe to re-run.
set -u
cd "$(dirname "$0")/.."
source scripts/_fanout.sh

N=${N:-9500}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
GPUS=${GPUS:-"0 1"}
# Concurrent jobs per GPU. Embedding leaves a device well short of saturated --
# most of the wall time is decoding and warping on the host -- so a second lane
# fills the gap. See scripts/_fanout.sh.
SLOTS=${SLOTS:-2}
SEED=${SEED:-0}
# 0.2 rather than the 0.1 the grid sweeps to. A separability test pool of n
# samples at alpha=0.1 uses 950 anomalies -- the entire pool at max_alpha=0.1,
# leaving none for the supervised probe, which needs anomalies the test pool
# never sees. 0.2 gives 1900: 950 for the pool, 950 spare. The extra rows cost
# seconds and every scenario's anomaly source is large enough (the smallest,
# attribute-bald, has 3477).
MAX_ALPHA=${MAX_ALPHA:-0.2}
# Feature caches are large -- 8.3 GB for 5 scenarios x 3 backbones at n=9500
# (inception's 2048-d features are more than half of it). They live in the repo
# under ./cache, which is gitignored. Override CACHE only if you mean to.
CACHE=${CACHE:-./cache}   # inside the repo; gitignored
# Where a DOMAIN-TRAINED backbone's per-scenario encoders live. Ignored by the
# pretrained backbones, which have no checkpoint of ours.
CKPT=${CKPT:-./checkpoints}

# one job per (scenario, backbone), fanned out over (GPU x slot) lanes
jobs=(); for sc in $SCENARIOS; do for bb in $BACKBONES; do jobs+=("$sc $bb"); done; done
mkdir -p "$CACHE" logs
echo "[$(date +%H:%M:%S)] ${#jobs[@]} jobs, n=$N -> $CACHE"
df -h "$CACHE" | tail -1

run_job () {   # $1 = device, $2 = scenario, $3 = backbone
  python experiments/cache_features.py --scenario "$2" --backbone "$3" \
    --n "$N" --seed "$SEED" --device "$1" --cache-dir "$CACHE" \
    --max-alpha "$MAX_ALPHA" --ckpt-dir "$CKPT"
}

fanout "$GPUS" "$SLOTS" "logs/cache_build" "${jobs[@]}"
echo "[$(date +%H:%M:%S)] all caches done"
du -sh "$CACHE"; ls "$CACHE"/*_n${N}_*.npz 2>/dev/null | wc -l
