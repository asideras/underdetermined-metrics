#!/usr/bin/env bash
# STAGE 09 -- THE DIAGNOSTIC RESULT: nothing detects a wrong finger count,
# everything detects a non-hand.
#
#   ./scripts/08_hands_eval.sh       # prerequisite: the ADM's features
#   ./scripts/09_hands_ad_ranking.sh
#
# Minutes on the CPU. It re-embeds nothing: it reads the feature files stage 08
# wrote and the HAND-ASSIGNED labels in manual_annotations/.
#
# THE LABELS are ordinal, assigned on a SHUFFLED sheet so the ranking under test
# cannot anchor them:
#
#   3  not a hand at all (the ADM's collapsed mode)   -- extreme semantic failure
#   2  a hand, but the finger count is wrong          -- subtle semantic failure
#   1  a perfect hand
#
# PAIRWISE, NOT ONE-VS-REST: class 3 is trivially far from the real manifold and
# would dominate any average. 2v1 carries the claim; 3v1 is the positive control
# that the detectors work at all when the failure is also distributional.
#
# WHAT IS ON TRIAL IS THE FEATURE SPACE, not the detector. Three spaces x eight
# unsupervised detectors, so a negative result cannot be blamed on one scoring
# rule; the supervised probe closes the question from above, with a
# label-permuted null beside it (at 21 positives that null is not 0.5 and has to
# be shown rather than assumed).
#
# FITTING IS UNSUPERVISED AND ON REAL DATA ONLY. Labels evaluate the ranking,
# never fit it.
#
# PRODUCES, all under output/09_hands_ad_ranking/
#   probe_labels.csv   the supervised upper bound + its permuted null
#   ad_ranking.csv     every (space, detector) x {2v1, 3v1}, AP and AUROC
#   ad_ranking_summary.csv  the paper table as a CSV
#   ad_ranking.tex     the paper's table
#   main_detect.tex    the main-text version
source "$(dirname "$0")/_lib.sh"

ZOO=${ZOO:-$REPO/output/08_hands_eval}
MODEL=${MODEL:-adm-hands128}
ANNOT=${ANNOT:-manual_annotations/hands128_adm}
LABELS=${LABELS:-$ANNOT/label225_TEMPLATE.csv}
KEY=${KEY:-$ANNOT/label225_KEY.csv}
RUNS=${RUNS:-5}

banner "STAGE 09  can any detector rank a six-fingered hand?"

need "$ZOO/features/${MODEL}_dinov2.npy" "./scripts/08_hands_eval.sh"
need "$ZOO/features/real_dinov2.npy" "./scripts/08_hands_eval.sh"
need "$LABELS" "the manual annotation pass (see $ANNOT/)"
# NOTE: the labels and the shuffle key are COMMITTED, hand-made artifacts. Nothing
# in this repo regenerates them -- the 225-cell sheet was drawn and annotated once.
need "$KEY" "nothing: $KEY is committed and cannot be regenerated"

# The probe runs FIRST: ad_ranking.py appends it below a rule as the upper bound
# on what each space contains, and silently omits it if the CSV is absent.
log "1/4  supervised probe (is finger count decodable at all?)"
if have "$OUT_DIR/probe_labels.csv"; then
    skip "the probe"
else
    python tailgen/experiments/probe_labels.py --labels "$LABELS" --key "$KEY" \
        --out-dir "$ZOO" --model "$MODEL" --csv "$OUT_DIR/probe_labels.csv" || fail "probe_labels"
fi

log "2/4  the detector battery, $RUNS fits per cell on fresh 80% reference subsamples"
if have "$OUT_DIR/ad_ranking.csv" "$OUT_DIR/ad_ranking.tex"; then
    skip "the battery"
else
    python tailgen/experiments/ad_ranking.py --labels "$LABELS" --key "$KEY" \
        --out-dir "$ZOO" --model "$MODEL" --runs "$RUNS" \
        --csv "$OUT_DIR/ad_ranking.csv" --tex "$OUT_DIR/ad_ranking.tex" \
        --probe-csv "$OUT_DIR/probe_labels.csv" || fail "ad_ranking"
fi

# Seconds, and a stale table is the one failure this stage must not ship, so it
# is rebuilt from the CSVs every time.
log "3/4  main-text table"
python tailgen/experiments/make_tables.py --in "$OUT_DIR" --out "$OUT_DIR" || fail "make_tables"

# The same numbers as a CSV, to check the printed table against cell by cell.
log "4/4  the table as a CSV"
python tailgen/experiments/ad_ranking_summary.py --in "$OUT_DIR" --out "$OUT_DIR" \
    || fail "ad_ranking_summary"

produced "$OUT_DIR/probe_labels.csv" "$OUT_DIR/ad_ranking.csv" \
         "$OUT_DIR/ad_ranking_summary.csv" \
         "$OUT_DIR/ad_ranking.tex" "$OUT_DIR/main_detect.tex"
summary
