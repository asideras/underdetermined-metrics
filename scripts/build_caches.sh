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

N=${N:-9500}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
GPUS=${GPUS:-"0 1"}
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

# one job per (scenario, backbone), dealt round-robin to the GPUs
jobs=(); for sc in $SCENARIOS; do for bb in $BACKBONES; do jobs+=("$sc $bb"); done; done
gpus=($GPUS); n_gpu=${#gpus[@]}
mkdir -p "$CACHE" logs
echo "[$(date +%H:%M:%S)] ${#jobs[@]} jobs, n=$N, over ${n_gpu} GPU(s) -> $CACHE"
df -h "$CACHE" | tail -1

worker () {          # $1 = gpu slot index
  local slot=$1 dev="cuda:${gpus[$1]}" i=0
  for job in "${jobs[@]}"; do
    if (( i % n_gpu == slot )); then
      set -- $job
      echo "[$(date +%H:%M:%S)] $1/$2 n=$N on $dev"
      python experiments/cache_features.py --scenario "$1" --backbone "$2" \
        --n "$N" --seed "$SEED" --device "$dev" --cache-dir "$CACHE" \
        --max-alpha "$MAX_ALPHA" \
        || echo "FAILED $1/$2"
    fi
    i=$((i+1))
  done
}

for s in $(seq 0 $((n_gpu-1))); do
  worker "$s" > "logs/cache_build_gpu${gpus[$s]}.log" 2>&1 &
done
wait
echo "[$(date +%H:%M:%S)] all caches done"
du -sh "$CACHE"; ls "$CACHE"/*_n${N}_*.npz 2>/dev/null | wc -l
