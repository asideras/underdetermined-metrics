#!/usr/bin/env bash
# The reviewer's two extra metrics over the (alpha, delta) grid, all four families.
#
#   ./extra_metrics/run.sh                       # everything: 60 sweeps, ~6600 cells
#   FAMILIES=elastic ./extra_metrics/run.sh      # one family
#   SMOKE=1 ./extra_metrics/run.sh               # 3 alphas x 2 deltas, one cell set
#
# Reads the stage-01 feature caches and writes ONLY under output/extra_metrics/.
# Nothing in tailgen/ or scripts/ is touched or needed beyond being imported:
# the sweep itself is tailgen/experiments/sweep_grid.py, reached through
# sweep_grid_extra.py, which registers `toppr` and `apbr` into the same registry
# the script reads. Deliberately NOT scripts/02_underdetermination.sh, whose
# plotting steps expect every metric to appear in plot_underdetermination's
# PRETTY_M / LOWER_IS_BETTER / METRIC_ORDER; only its sweep loop and its
# backbone merge are reproduced here.
#
# Cleanup: rm -rf extra_metrics output/extra_metrics
set -u
cd "$(dirname "$0")/.."
REPO=$PWD

FAMILIES=${FAMILIES:-"elastic noise blur jpeg"}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"inception clip dinov2"}
METRICS=${METRICS:-"toppr apbr"}
N=${N:-9500}
DEV=${DEV:-"cuda:0"}
CACHE=${CACHE:-./cache}
OUT_ROOT=${OUT_ROOT:-$REPO/output/extra_metrics}
SMOKE=${SMOKE:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
if [ -n "$SMOKE" ]; then
    FAMILIES=${FAMILIES_SMOKE:-elastic}
    SCENARIOS=${SCENARIOS_SMOKE:-ood-faces}
    BACKBONES=${BACKBONES_SMOKE:-dinov2}
    EXTRA_ARGS="--alphas 0 0.05 0.1 --deltas 0 2.5"
    OUT_ROOT=${OUT_ROOT_SMOKE:-$REPO/output/extra_metrics/_smoke}
fi

ts() { date +%H:%M:%S; }
log() { echo "[$(ts)] $*"; }
fail() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }

log "extra metrics: $METRICS"
log "families: $FAMILIES"
log "scenarios: $SCENARIOS"
log "backbones: $BACKBONES"
log "out: $OUT_ROOT"

t_all=$(date +%s)
for fam in $FAMILIES; do
    OUT=$OUT_ROOT/$fam
    mkdir -p "$OUT"
    for sc in $SCENARIOS; do
        for bb in $BACKBONES; do
            dst=$OUT/_$bb/grid_$sc.csv
            if [ -s "$dst" ]; then log "skip  $fam/$sc/$bb (have $dst)"; continue; fi
            log "sweep $fam/$sc/$bb"
            python extra_metrics/sweep_grid_extra.py \
                --scenario "$sc" --backbone "$bb" --n "$N" \
                --metrics $METRICS --device "$DEV" --cache-dir "$CACHE" \
                --degradation "$fam" --out "$OUT/_$bb" $EXTRA_ARGS \
                > "$OUT/_$bb.$sc.log" 2>&1 \
                || { tail -20 "$OUT/_$bb.$sc.log"; fail "sweep $fam/$sc/$bb"; }
        done
    done

    # ---- merge the per-backbone files into one grid per scenario -------------
    # Identical to the merge in scripts/02_underdetermination.sh, including the
    # round_trip float parsing and the rounded join keys: s_in is derived from
    # delta_pct independently per backbone, so two evaluations of one formula can
    # land 1 ULP apart and silently orphan rows.
    log "merge  $fam"
    python - "$OUT" "$SCENARIOS" "$BACKBONES" <<'PY' || fail "merge $fam"
import os, sys, pandas as pd
out, scenarios, backbones = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
KEY = ["scenario", "alpha", "delta_pct"]
for sc in scenarios:
    merged = None
    for bb in backbones:
        p = os.path.join(out, f"_{bb}", f"grid_{sc}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, float_precision="round_trip")
        for c in ("alpha", "delta_pct"):
            d[c] = d[c].round(6)
        extra = [c for c in ("degradation", "s_in", "n_inliers", "n_anomalies",
                             "n_total") if c in d.columns]
        cols = KEY + (extra if merged is None else []) + \
               [c for c in d.columns if c.startswith(f"{bb}_")]
        merged = d[cols] if merged is None else merged.merge(
            d[cols], on=KEY, how="outer", validate="one_to_one")
    if merged is None:
        continue
    merged.to_csv(os.path.join(out, f"grid_{sc}.csv"), index=False)
    lv = os.path.join(out, f"_{backbones[0]}", f"levels_{sc}.csv")
    if os.path.exists(lv):
        pd.read_csv(lv, float_precision="round_trip").to_csv(
            os.path.join(out, f"levels_{sc}.csv"), index=False)
    print(f"  grid_{sc}.csv  {len(merged)} cells, "
          f"{len([c for c in merged.columns if c not in KEY])} metric columns")
PY
done

log "sweeps done in $((($(date +%s) - t_all) / 60)) min"
# NO_PLOT=1 when the families are being split across GPUs: the plotting step
# reduces ALL of them into one table, so it has to run once, after both halves.
if [ -z "$SMOKE" ] && [ -z "${NO_PLOT:-}" ]; then
    log "figures, CSV and rebuttal table"
    python extra_metrics/plot_extra.py --root "$OUT_ROOT" \
        --families "$FAMILIES" --scenarios "$SCENARIOS" --backbones "$BACKBONES" \
        || fail "plot_extra"
fi
log "-> $OUT_ROOT"
