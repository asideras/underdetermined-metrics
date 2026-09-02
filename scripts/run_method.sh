#!/usr/bin/env bash
# RUN YOUR METHOD ON THE FINISHED GRID -- and nothing else.
#
# The baselines in output/underdetermination/ are done. Re-running them would
# burn minutes reproducing numbers that already exist and, worse, would let a
# stray flag change them. So this script:
#
#   1. scores ONLY the metrics named in $METHODS, off the same feature cache,
#      over the same (alpha, delta) cells the finished run used -- the cells are
#      read back OUT of grid_<scenario>.csv rather than re-specified, so they
#      cannot drift;
#   2. merges the new columns into a COPY of the finished grids, after asserting
#      cell-by-cell that the key columns are identical. Nothing under
#      output/underdetermination/ is written to;
#   3. draws the figures with the paper's own plotting code, plus a summary
#      comparing the method against every baseline at a glance.
#
#   ./scripts/run_method.sh                              # null_energy, all 5 scenarios
#   METHODS="mymetric" ./scripts/run_method.sh
#   SCENARIOS=ood-faces BACKBONES=clip ./scripts/run_method.sh
set -u
cd "$(dirname "$0")/.."

N=${N:-9500}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
METHODS=${METHODS:-"null_energy"}              # registry names, NOT the baselines
BASE=${BASE:-"./output/underdetermination"}   # the finished run, read-only
OUT=${OUT:-"./output/method"}
DEV=${DEV:-"cuda:0"}
CACHE=${CACHE:-./cache}
SCORE_K=${SCORE_K:-50}
SCORE_R=${SCORE_R:-20}     # rank of the local subspace; must be < SCORE_K
SCORE_Q=${SCORE_Q:-0.1}

mkdir -p "$OUT"
echo "method(s): $METHODS   baselines read from: $BASE   -> $OUT"

for sc in $SCENARIOS; do
  # The axes come from the finished grid, so "the exact same inputs" is enforced
  # rather than retyped. A missing baseline is a hard stop, not a silent rescan.
  AXES=$(python experiments/grid_axes.py "$BASE/grid_$sc.csv") || exit 1
  ALPHAS=$(sed -n 1p <<<"$AXES")
  DELTAS=$(sed -n 2p <<<"$AXES")
  for bb in $BACKBONES; do
    python experiments/sweep_grid.py --scenario "$sc" --backbone "$bb" --n "$N" \
      --metrics $METHODS --score-k "$SCORE_K" --score-r "$SCORE_R" --score-q "$SCORE_Q" \
      --alphas $ALPHAS --deltas $DELTAS \
      --device "$DEV" --cache-dir "$CACHE" --out "$OUT/_$bb" || exit 1
  done
done

python - "$BASE" "$OUT" "$SCENARIOS" "$BACKBONES" <<'MERGE'
import os, sys, numpy as np, pandas as pd

base, out, scenarios, backbones = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split()

# What a cell IS: the scenario, the two axis coordinates, and the three slice
# sizes. All exactly representable, so they join reliably.
KEY = ["scenario", "alpha", "delta_pct", "n_inliers", "n_anomalies", "n_total"]
# s_in is deliberately NOT a join key. It is a derived float, and the finished
# CSVs carry it 1 ULP off the cache meta for a few delta levels -- an artefact of
# the pipeline's own read-merge-write, not a different warp. Joining on it drops
# those rows to NaN in silence. It is checked to tolerance instead.
DERIVED = ["s_in"]


def load(p):
    # pandas' DEFAULT csv float parser is fast and ~1 ULP lossy, so a plain
    # read-merge-write perturbs the last digit of finished baseline values. This
    # script promises the baselines are untouched; "untouched" has to mean it.
    return pd.read_csv(p, float_precision="round_trip")


def key_of(df):
    d = df[KEY].copy()
    for c in ("alpha", "delta_pct"):
        d[c] = d[c].round(9)
    return d.sort_values(KEY).reset_index(drop=True)


for sc in scenarios:
    b = load(os.path.join(base, "grid_%s.csv" % sc))
    merged = b
    for bb in backbones:
        m = load(os.path.join(out, "_" + bb, "grid_%s.csv" % sc))
        # The identity check: same cells, same slice sizes, same warp scale. If it
        # passes, the method was handed the inputs the baselines were scored on.
        if not key_of(b).equals(key_of(m)):
            sys.exit(f"[{sc}/{bb}] the method's cells differ from the finished run's: "
                     f"baseline {len(b)}, method {len(m)}. They must agree on {KEY}.")
        for c in DERIVED:
            if not np.allclose(b.sort_values(KEY)[c], m.sort_values(KEY)[c], rtol=1e-9):
                sys.exit(f"[{sc}/{bb}] {c} disagrees beyond round-off -- the method ran "
                         f"against a different degradation scale.")
        new = [c for c in m.columns if c.startswith(bb + "_") and c not in b.columns]
        if not new:
            sys.exit(f"[{sc}/{bb}] no new metric columns; is $METHODS a baseline name?")
        left, right = b.copy(), m[KEY + new].copy()
        for c in ("alpha", "delta_pct"):
            left[c], right[c] = left[c].round(9), right[c].round(9)
        merged = merged.assign(**{c: left[c] for c in ("alpha", "delta_pct")}).merge(
            right, on=KEY, how="left", validate="one_to_one")
        # A float key that fails to match yields NaN rather than an error. Refuse it.
        if merged[new].isna().any().any():
            n_bad = int(merged[new].isna().any(axis=1).sum())
            sys.exit(f"[{sc}/{bb}] {n_bad} cells got no method value -- the join did not "
                     f"line up.")
    # Restore the finished run's own float text for the key columns, so the
    # rounding used to make the join robust never reaches the file.
    merged[b.columns] = b

    dst = os.path.join(out, "grid_%s.csv" % sc)
    merged.to_csv(dst, index=False)
    # Read it back and prove the finished columns survived byte-for-byte.
    if not load(dst)[b.columns].equals(b):
        sys.exit(f"[{sc}] the merge perturbed a finished baseline value -- refusing to "
                 f"leave {dst} in place.")
    lv = os.path.join(base, "levels_%s.csv" % sc)
    if os.path.exists(lv):
        load(lv).to_csv(os.path.join(out, "levels_%s.csv" % sc), index=False)
    print(f"  grid_{sc}.csv  {len(merged)} cells, baselines intact, added: "
          f"{[c for c in merged.columns if c not in b.columns]}")
MERGE
[ $? -eq 0 ] || exit 1

# The paper's plotter: per-scenario overviews with the method appended rightmost,
# beside the five baselines, plus the verticality table.
python experiments/verticality.py --in "$OUT" || exit 1
# The at-a-glance summary: method vs every baseline, every scenario, one page.
python experiments/plot_method.py --in "$OUT" --methods $METHODS || exit 1
# The delta = 0 slice: response to contamination with no fidelity loss at all.
python experiments/plot_delta0.py --in "$OUT" --methods $METHODS || exit 1
