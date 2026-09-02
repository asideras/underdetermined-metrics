#!/usr/bin/env bash
# RUN YOUR DETECTOR ON THE FINISHED SEPARABILITY STUDY -- and nothing else.
#
# The companion to scripts/run_method.sh, on the other experiment. The eight
# unsupervised baselines and the supervised ceiling in
# output/ad_separability/ are done; refitting them would cost minutes and could
# only make them move. This scores ONLY $SCORERS, off the same feature cache,
# with the same pools ($N, $ALPHA), and folds the rows into a COPY of the
# finished CSV. --merge refuses to recompute a row that is already there, so
# "the baselines are untouched" is enforced rather than promised.
#
# Add your detector to NEW_SCORERS in experiments/ad_separability.py first.
#
#   ./scripts/run_method_ad.sh
#   SCORERS="My detector" ./scripts/run_method_ad.sh
set -u
cd "$(dirname "$0")/.."

N=${N:-9500}
ALPHA=${ALPHA:-0.1}
SCENARIOS=${SCENARIOS:-"ood-faces ood-scenes attribute-bald attribute-glasses count-shapes"}
BACKBONES=${BACKBONES:-"clip inception dinov2"}
SCORERS=${SCORERS:-"NSE null-space energy"}
SCORE_K=${SCORE_K:-50}     # must match scripts/run_method.sh, or the two
SCORE_R=${SCORE_R:-20}     # experiments are measuring different statistics
BASE=${BASE:-"./output/ad_separability"}      # the finished run, read-only
OUT=${OUT:-"./output/method_ad"}
CACHE=${CACHE:-./cache}

# The finished CSV is named after the backbones it covers, so the merge target
# follows from $BACKBONES the same way.
NAME="ad_$(echo "$BACKBONES" | tr ' ' '_').csv"
if [ ! -f "$BASE/$NAME" ]; then
  echo "no finished separability run at $BASE/$NAME -- run ./scripts/ad_separability.sh first" >&2
  exit 1
fi

mkdir -p "$OUT"
echo "scorer(s): $SCORERS   baselines read from: $BASE/$NAME   -> $OUT/$NAME"

python experiments/ad_separability.py \
  --scenarios $SCENARIOS --backbones $BACKBONES --n "$N" --alpha "$ALPHA" \
  --scorers "$SCORERS" --score-k "$SCORE_K" --score-r "$SCORE_R" --merge "$BASE/$NAME" --csv-name "$NAME" \
  --cache-dir "$CACHE" --out "$OUT"
