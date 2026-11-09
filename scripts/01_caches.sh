#!/usr/bin/env bash
# STAGE 01 -- feature caches for every (scenario, backbone). Build ONCE, sweep forever.
#
#   tmux new -s cache
#   ./scripts/01_caches.sh
#
# THE EXPENSIVE STAGE of the benchmark half of the paper: ~8.9 GB and GPU hours.
# cache_features.py pays the image->feature cost once, after which
# 02_underdetermination.sh scores a whole 121-cell grid in seconds for any
# metric, and 03/04 read the same bit-identical features.
#
# Needed by: 02_underdetermination.sh, 04_aggregation.sh, 05_ceilings.sh.
#
# n is uniform across scenarios so the grids are comparable; 9500 is the cap,
# set by attribute-bald (Pr and the inlier pool are disjoint halves of 19010).
# Caches already on disk at this n are skipped by cache_features.py itself, so
# this is safe to re-run and resumes a killed build.
source "$(dirname "$0")/_lib.sh"
source "$(dirname "$0")/_fanout.sh"

N=${N:-9500}
# Which degradation family's caches to build. One family per run: a cache is
# the features of DEGRADED images, so each family is its own set of files
# (elastic keeps the original names; the rest carry the family in the stem).
DEG=${DEG:-elastic}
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
CACHE=${CACHE:-./cache}   # inside the repo; gitignored

banner "STAGE 01  feature caches ($DEG)"

jobs=(); for sc in $SCENARIOS; do for bb in $BACKBONES; do jobs+=("$sc $bb"); done; done
mkdir -p "$CACHE"
log "${#jobs[@]} jobs, n=$N, degradation=$DEG -> $CACHE"
df -h "$CACHE" | tail -1

run_job () {   # $1 = device, $2 = scenario, $3 = backbone
    python tailgen/experiments/cache_features.py --scenario "$2" --backbone "$3" \
        --n "$N" --seed "$SEED" --device "$1" --cache-dir "$CACHE" \
        --max-alpha "$MAX_ALPHA" --degradation "$DEG"
}

fanout "$GPUS" "$SLOTS" "$LOG_DIR/lane" "${jobs[@]}"

suffix=""; [ "$DEG" = "elastic" ] || suffix="_$DEG"
built=$(glob_count "$CACHE/*${suffix}_n${N}_*.npz")
log "$built cache files, $(du -sh "$CACHE" | cut -f1)"
[ "$built" -ge 1 ] || fail "no caches were written -- see $LOG_DIR/lane_lane*.log"

produced "$CACHE"
summary
