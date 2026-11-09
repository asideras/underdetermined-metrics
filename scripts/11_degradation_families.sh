#!/usr/bin/env bash
# STAGE 11 -- the reviewer's ablation: the SAME experiments as stages 01/02/05,
# run again for the three degradation families that are not the elastic warp.
#
#   ./scripts/11_degradation_families.sh            # noise, blur, jpeg
#   FAMILIES=jpeg ./scripts/11_degradation_families.sh
#
# Nothing about the experimental setup changes. Same n, same seed, same
# backbones, same metrics, same estimators, same tables and figures. The only
# difference is which pixel-space degradation the delta axis applies, which is
# selected by the DEG variable the three stages already take.
#
# Each family writes to its OWN directories, so the elastic results the paper
# reports are never touched:
#
#   cache/<scenario>_<backbone>_<family>_n9500_seed0.npz
#   output/02_underdetermination/<family>/   grids, contours, verticality, exchange rate
#   output/05_ceilings/<family>/             ceilings.csv, ceilings_summary.csv
source "$(dirname "$0")/_lib.sh"

FAMILIES=${FAMILIES:-"noise blur jpeg"}
# The four scenarios the reviewer's question is being answered on.
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald count-shapes"}
GATE=${GATE:-}       # a log that must contain "IDENTICAL" before anything runs

banner "STAGE 11  degradation families: $FAMILIES"

if [ -n "$GATE" ]; then
    log "waiting for the elastic regression check: $GATE"
    while ! grep -qE "^(IDENTICAL|[0-9]+ ARRAYS DIFFER)" "$GATE" 2>/dev/null; do sleep 30; done
    grep -q "^IDENTICAL" "$GATE" \
        || fail "elastic regression check did not come back IDENTICAL -- see $GATE"
    log "gate passed: the refactored code reproduces the committed elastic cache bit for bit"
fi

for fam in $FAMILIES; do
    banner "FAMILY $fam  (1/3 caches)"
    DEG="$fam" SCENARIOS="$SCENARIOS" STAGE=01_caches OUT_DIR="$REPO/output/01_caches" \
        LOG_DIR="$REPO/logs/01_caches_$fam" ./scripts/01_caches.sh || fail "01_caches $fam"

    banner "FAMILY $fam  (2/3 grid)"
    DEG="$fam" SCENARIOS="$SCENARIOS" STAGE=02_underdetermination \
        ./scripts/02_underdetermination.sh || fail "02_underdetermination $fam"

    banner "FAMILY $fam  (3/3 ceilings)"
    DEG="$fam" SCENARIOS="$SCENARIOS" STAGE=05_ceilings \
        ./scripts/05_ceilings.sh || fail "05_ceilings $fam"

    produced "$REPO/output/02_underdetermination/$fam" "$REPO/output/05_ceilings/$fam"
done

summary
