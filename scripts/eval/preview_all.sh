#!/usr/bin/env bash
# =============================================================================
# Batch-render eval_preview.html for every eval run under experiments/eval/.
#
# Idempotent: skips runs that already have eval_preview.html. Pass --force / -f
# to re-render all. Skips incomplete runs (those missing per_question.jsonl).
#
# Usage:
#   scripts/eval/preview_all.sh           # render only missing previews
#   scripts/eval/preview_all.sh --force   # re-render every run
#   scripts/eval/preview_all.sh <dir>     # render just one run dir (passes
#                                         # straight through to `eval preview`)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

force=false
single_dir=""

case "${1:-}" in
    --force|-f) force=true ;;
    "") ;;
    *)
        if [[ -d "$1" ]]; then
            single_dir="$1"
        else
            echo "error: '$1' is not --force/-f and not an existing directory" >&2
            exit 2
        fi
        ;;
esac

# Single-run shortcut.
if [[ -n "$single_dir" ]]; then
    uv run python -m xrag.cli eval preview --input "$single_dir"
    exit 0
fi

experiments_dir="experiments/eval"
total=0 rendered=0 skipped=0 incomplete=0

for run_dir in "$experiments_dir"/*/; do
    [[ -d "$run_dir" ]] || continue
    total=$((total + 1))

    if [[ ! -f "${run_dir}per_question.jsonl" ]]; then
        incomplete=$((incomplete + 1))
        continue
    fi

    if [[ -f "${run_dir}eval_preview.html" && "$force" != "true" ]]; then
        skipped=$((skipped + 1))
        continue
    fi

    uv run python -m xrag.cli eval preview --input "${run_dir%/}"
    rendered=$((rendered + 1))
done

echo ""
echo "Done. ${rendered} rendered · ${skipped} already had eval_preview.html · ${incomplete} incomplete · ${total} total."
