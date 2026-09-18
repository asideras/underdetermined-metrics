# Shared helpers for the numbered reproduction scripts. Sourced, never run.
#
# THE CONTRACT EVERY NUMBERED SCRIPT KEEPS
#
#   * It is re-runnable. A stage whose outputs are already on disk is SKIPPED
#     with a line saying so, so a script that died halfway resumes instead of
#     spending the GPU hours again. `FORCE=1` redoes everything.
#   * It states its prerequisites up front via `need`, and stops with the name
#     of the script that produces them rather than failing deep inside Python.
#   * It ends by printing the artifacts it produced, so the last lines of the
#     log are the answer to "did this give me the figure?".
#
# Every script is run from anywhere; they all cd to the repo root themselves.

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# THE ONE NAMING RULE. A stage writes its CSVs, figures and tables to
# output/<its own filename>/ and its logs to logs/<its own filename>/, both
# derived from $0 rather than typed, so the mapping from a script to its output
# cannot drift and "where did this figure come from" is answered by the path.
#
#   scripts/02_underdetermination.sh  ->  output/02_underdetermination/
#                                         logs/02_underdetermination/
#
# figures/ is NOT written by any stage. It holds the figures as they appear in
# the paper; copy a regenerated one over by hand once it has been looked at.
STAGE=${STAGE:-$(basename "$0" .sh)}
OUT_DIR=${OUT_DIR:-$REPO/output/$STAGE}
LOG_DIR=${LOG_DIR:-$REPO/logs/$STAGE}
mkdir -p "$OUT_DIR" "$LOG_DIR"

FORCE=${FORCE:-0}

log()  { echo "[$(date '+%F %T')] $*"; }
fail() { echo "[$(date '+%F %T')] FAILED: $*" >&2; exit 1; }

# have <path>...  -- true when every path exists AND FORCE is off.
# The idiom is `if have <output>; then skip "..."; else ...; fi`, written out
# rather than hidden in a runner so each script reads as the commands it runs.
have() {
    [ "${FORCE}" = "1" ] && return 1
    local p
    for p in "$@"; do [ -e "$p" ] || return 1; done
    return 0
}

skip() { log "skip  $* (already on disk; FORCE=1 to redo)"; }

# need <path> <what produces it>  -- a prerequisite, named by its producer.
need() {
    [ -e "$1" ] || fail "missing $1 -- run $2 first"
}

# glob_count <pattern>  -- how many paths a glob matches (0 when it matches none).
glob_count() {
    local n=0 p
    for p in $1; do [ -e "$p" ] && n=$((n + 1)); done
    echo "$n"
}

banner() {
    echo
    echo "=============================================================="
    echo "  $*"
    echo "=============================================================="
}

# produced <path>...  -- collected and printed by `summary` at the end.
_PRODUCED=()
produced() { _PRODUCED+=("$@"); }
summary() {
    echo
    log "DONE. Artifacts (under $OUT_DIR):"
    local p
    for p in "${_PRODUCED[@]}"; do
        if [ -e "$p" ]; then echo "    $p"
        else echo "    $p   (MISSING -- check the log above)"; fi
    done
}
