#!/usr/bin/env bash
# STAGE 02 -- THE UNDERDETERMINATION EXPERIMENT, and every figure read off it.
#
#   ./scripts/01_caches.sh          # prerequisite
#   ./scripts/02_underdetermination.sh
#
# One metric value, many distinct failure modes. Scores the (alpha, delta) grid
# for every cached (scenario, backbone), merges the backbones into one
# grid_<scenario>.csv, and draws everything the paper reads off that grid.
# Seconds to minutes, not hours: the features are already cached.
#
# PRODUCES, all under output/02_underdetermination/
#   grid_<scenario>.csv        the grid itself
#   <scenario>_overview.png    every metric, one figure
#   verticality.csv            the contour-angle summary
#   exchange_rate.csv          d delta / d alpha along the level sets
#   main_dinov2_<R>x<C>.png    main text: DINOv2, every metric x 2 scenarios
#   verticality_main.png       main text: verticality, one compact row
#   exchange_rate_main.png     main text: the exchange rate
#
# The last three are DERIVED from the grid CSVs, so they redraw in seconds after
# a plotting change without touching the sweep.
source "$(dirname "$0")/_lib.sh"

N=${N:-9500}
DEG=${DEG:-elastic}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
METRICS=${METRICS:-"fd prdc mmd"}
# A non-elastic family writes under its own subdirectory, so the paper's
# elastic grids and figures are never overwritten by an ablation run.
if [ "$DEG" = "elastic" ]; then DEG_DIR=$OUT_DIR; else DEG_DIR=$OUT_DIR/$DEG; fi
mkdir -p "$DEG_DIR"
OUT=${OUT:-$DEG_DIR}
FIGS=${FIGS:-$DEG_DIR}     # figures land beside the CSVs they come from
DEV=${DEV:-"cuda:0"}
CACHE=${CACHE:-./cache}

banner "STAGE 02  underdetermination ($DEG)"


# ---- the sweep: one file per (scenario, backbone) --------------------------
# The pending list is built BEFORE the cache is demanded, so a clone that already
# has the committed grids can redraw the figures without an 8.9 GB feature cache
# it would never read.
pending=()
for sc in $SCENARIOS; do
    for bb in $BACKBONES; do
        if have "$OUT/_$bb/grid_$sc.csv"; then skip "sweep $sc/$bb"
        else pending+=("$sc $bb"); fi
    done
done

if [ ${#pending[@]} -gt 0 ]; then
    need "$CACHE" "./scripts/01_caches.sh"
    log "sweeping the (alpha, delta) grid: ${#pending[@]} cell(s)"
    for job in "${pending[@]}"; do
        set -- $job
        python tailgen/experiments/sweep_grid.py --scenario "$1" --backbone "$2" --n "$N" \
            --metrics $METRICS --device "$DEV" --cache-dir "$CACHE" \
            --degradation "$DEG" --out "$OUT/_$2" || fail "sweep_grid $1/$2"
    done
fi

# ---- merge the per-backbone files into one grid per scenario ---------------
# sweep_grid.py writes a whole file per backbone, so a naive run into $OUT would
# drop the other backbones on the floor.
log "merging backbones into grid_<scenario>.csv"
python - "$OUT" "$SCENARIOS" "$BACKBONES" <<'PY' || fail "merge"
import os, sys, pandas as pd
out, scenarios, backbones = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
# Identity columns only. s_in is DERIVED from delta_pct and is a float computed
# independently per backbone, so two evaluations of one formula can land 1 ULP
# apart and silently orphan rows.
KEY = ["scenario","alpha","delta_pct"]
for sc in scenarios:
    merged = None
    for bb in backbones:
        p = os.path.join(out, f"_{bb}", f"grid_{sc}.csv")
        # round_trip: pandas' default csv float parser is ~1 ULP lossy, which
        # perturbs the last digit of the per-backbone numbers on the way into
        # the merged grid, and then anything joining on those columns misses.
        d = pd.read_csv(p, float_precision="round_trip")
        for c in ("alpha", "delta_pct"):
            d[c] = d[c].round(6)
        extra = [c for c in ("degradation","s_in","n_inliers","n_anomalies","n_total")
                 if c in d.columns]
        cols = KEY + (extra if merged is None else []) + [c for c in d.columns if c.startswith(f"{bb}_")]
        merged = d[cols] if merged is None else merged.merge(
            d[cols], on=KEY, how="outer", validate="one_to_one")
    merged.to_csv(os.path.join(out, f"grid_{sc}.csv"), index=False)
    # the degradation axis is backbone-independent; keep one copy
    lv = os.path.join(out, f"_{backbones[0]}", f"levels_{sc}.csv")
    if os.path.exists(lv):
        pd.read_csv(lv, float_precision="round_trip").to_csv(
            os.path.join(out, f"levels_{sc}.csv"), index=False)
    print(f"  grid_{sc}.csv  {len(merged)} cells, "
          f"{len([c for c in merged.columns if c not in KEY])} metric columns")
PY

# ---- the figures, all derived from the merged grids ------------------------
log "contour overviews"
python tailgen/experiments/plot_underdetermination.py --in "$OUT" || fail "plot_underdetermination"

# verticality.csv is the single source of "which metrics exist" -- both
# main-text plotters below select their series from it -- so it is rebuilt here,
# before them, every run. It used to be written by the method harness under a
# second name, which went stale the moment that harness was removed.
log "verticality table"
python tailgen/experiments/verticality.py --in "$OUT" || fail "verticality"

log "main-text figures"
# No --out: the filename encodes the grid shape (rows x metric columns), so the
# plotter derives it. Adding a metric renames the figure rather than mislabelling it.
MAIN_FIG=$(python tailgen/experiments/plot_main_figure.py --in "$OUT" | sed -n 's/^-> //p') \
    || fail "plot_main_figure"
python tailgen/experiments/plot_verticality_main.py --in "$OUT" \
    --out "$FIGS/verticality_main.png" || fail "plot_verticality_main"
python tailgen/experiments/plot_exchange_rate.py --in "$OUT" \
    --out "$FIGS/exchange_rate_main.png" || fail "plot_exchange_rate"

produced "$OUT/grid_ood-faces.csv" "$OUT/attribute-glasses_overview.png" \
         "$OUT/verticality.csv" "$OUT/exchange_rate.csv" \
         "${MAIN_FIG:-$FIGS/main_dinov2_2x6.png}" "$FIGS/verticality_main.png" \
         "$FIGS/exchange_rate_main.png"
summary
