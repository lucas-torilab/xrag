#!/usr/bin/env bash
# =============================================================================
# Render an interactive HTML preview for the latest eval run.
#
# Picks the most recently modified directory under experiments/eval/, runs
# `rag-cli eval preview` on it, and (if BROWSER is set or `xdg-open`/`open`
# is on PATH) opens the rendered eval_preview.html.
#
# Usage:
#   scripts/eval/preview_latest.sh                    # latest run, all configs
#   scripts/eval/preview_latest.sh rag-ir-mvp3        # latest run matching prefix
#   scripts/eval/preview_latest.sh -o /tmp/p.html     # custom output path
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

EXPERIMENTS_DIR="experiments/eval"
OUTPUT=""
PREFIX=""

# Parse args: optional --output/-o flag, then optional config-prefix positional.
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output) OUTPUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,16p' "$0"; exit 0 ;;
    -*) echo "unknown flag: $1" >&2; exit 2 ;;
    *) PREFIX="$1"; shift ;;
  esac
done

if [[ ! -d "$EXPERIMENTS_DIR" ]]; then
  echo "ERROR: $EXPERIMENTS_DIR not found — no eval runs to preview" >&2
  exit 1
fi

# Pick the latest run by parsing the trailing `-YYYYMMDD-HHMM` suffix from
# each dir name (the run timestamp baked in by `_auto_experiment_dir`).
# Avoids mtime-based picks since writing eval_preview.html bumps the parent's
# mtime and would mask the actual run order.
LATEST=$(uv run python - "$EXPERIMENTS_DIR" "$PREFIX" <<'PY'
import re
import sys
from pathlib import Path

root, prefix = Path(sys.argv[1]), sys.argv[2]
SUFFIX_RE = re.compile(r"-(\d{8})-(\d{4})$")
candidates = []
for p in root.iterdir():
    if not p.is_dir():
        continue
    if prefix and not p.name.startswith(prefix):
        continue
    m = SUFFIX_RE.search(p.name)
    if not m:
        continue
    candidates.append((m.group(1), m.group(2), p))
if not candidates:
    sys.exit("no matching eval-run dirs (need <stem>-YYYYMMDD-HHMM)")
candidates.sort()
print(candidates[-1][2])
PY
)

echo "Latest run: $LATEST"

if [[ -n "$OUTPUT" ]]; then
  uv run python -m xrag.cli eval preview --input "$LATEST" --output "$OUTPUT"
  RENDERED="$OUTPUT"
else
  uv run python -m xrag.cli eval preview --input "$LATEST"
  RENDERED="$LATEST/eval_preview.html"
fi

# Open in a browser when possible (macOS `open`, Linux `xdg-open`, or $BROWSER).
if [[ -n "${BROWSER:-}" ]]; then
  "$BROWSER" "$RENDERED" >/dev/null 2>&1 &
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$RENDERED" >/dev/null 2>&1 &
elif command -v open >/dev/null 2>&1; then
  open "$RENDERED" >/dev/null 2>&1 &
else
  echo "Open in a browser: file://$(realpath "$RENDERED")"
fi
