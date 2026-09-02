#!/usr/bin/env bash
# THE UNDERDETERMINATION EXPERIMENT: one metric value, many distinct failure
# modes. Scores the (alpha, delta) grid for every cached (scenario, backbone),
# merges the backbones into one grid_<scenario>.csv, and draws the iso-contours
# plus iso_pairs.csv -- pairs of cells with equal metric value but very
# different contamination. Seconds, not hours: the features are already cached.
#
#   ./scripts/underdetermination.sh                      # baselines only
#   METRICS="fd prdc mymetric" ./scripts/underdetermination.sh
set -u
cd "$(dirname "$0")/.."

N=${N:-9500}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
METRICS=${METRICS:-"fd prdc"}          # baselines only: no candidate method
OUT=${OUT:-"./output/underdetermination"}
DEV=${DEV:-"cuda:0"}
CACHE=${CACHE:-./cache}   # inside the repo; gitignored

mkdir -p "$OUT"
for sc in $SCENARIOS; do
  for bb in $BACKBONES; do
    python experiments/sweep_grid.py --scenario "$sc" --backbone "$bb" --n "$N" \
      --metrics $METRICS --device "$DEV" --cache-dir "$CACHE" \
      --out "$OUT/_$bb" || exit 1
  done
done

python - "$OUT" "$SCENARIOS" "$BACKBONES" <<'PY'
import os, sys, pandas as pd
out, scenarios, backbones = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
KEY = ["scenario","alpha","delta_pct","s_in","n_inliers","n_anomalies","n_total"]
for sc in scenarios:
    merged = None
    for bb in backbones:
        p = os.path.join(out, f"_{bb}", f"grid_{sc}.csv")
        # round_trip: pandas' default csv float parser is ~1 ULP lossy, which
        # perturbs the last digit of the per-backbone numbers on the way into
        # the merged grid, and then anything joining on those columns misses.
        d = pd.read_csv(p, float_precision="round_trip")
        cols = KEY + [c for c in d.columns if c.startswith(f"{bb}_")]
        merged = d[cols] if merged is None else merged.merge(d[cols], on=KEY, how="outer")
    merged.to_csv(os.path.join(out, f"grid_{sc}.csv"), index=False)
    # the degradation axis is backbone-independent; keep one copy
    lv = os.path.join(out, f"_{backbones[0]}", f"levels_{sc}.csv")
    if os.path.exists(lv):
        pd.read_csv(lv, float_precision="round_trip").to_csv(
            os.path.join(out, f"levels_{sc}.csv"), index=False)
    print(f"  grid_{sc}.csv  {len(merged)} cells, "
          f"{len([c for c in merged.columns if c not in KEY])} metric columns")
PY

python experiments/plot_underdetermination.py --in "$OUT"
