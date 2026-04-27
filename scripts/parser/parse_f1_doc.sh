#!/usr/bin/env bash

set -euo pipefail

# Resolve repo root (script lives at scripts/dev/parse_f1_doc.sh).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DEV_DIR="data/dev/ir_document"
F1_DOC_DIR="$DEV_DIR/f1-doc"
PARSE_CONFIG="configs/parsers/parse-f1-doc-local.yml"


PREPROCESS_CONFIG="configs/preprocess.yml"
CHUNK_CONFIG="configs/chunkers/section-table.yml"

PARSED_JSON="$F1_DOC_DIR/parsed/unstructured_elements.json"
NORMALIZED_JSON="$F1_DOC_DIR/normalized/elements.json"
CHUNKS_JSON="$F1_DOC_DIR/chunked/chunks.json"

if [[ ! -f "$PARSE_CONFIG" ]]; then
  echo "ERROR: parser config missing: $PARSE_CONFIG" >&2
  exit 1
fi

mkdir -p "$F1_DOC_DIR"

echo "============================================================"
echo "  F-1 IPO doc — parser + preprocess + chunk pipeline"
echo "  Output dir: $F1_DOC_DIR"
echo "============================================================"

# ----------------------------------------------------------------------
# Step 1 — Parser (Unstructured hi_res_partition)
# ----------------------------------------------------------------------
if [[ "${SKIP_PARSER:-0}" == "1" ]]; then
  echo
  echo "[1/4] parser            SKIPPED (SKIP_PARSER=1)"
  if [[ ! -f "$PARSED_JSON" ]]; then
    echo "ERROR: SKIP_PARSER=1 but no parsed output at $PARSED_JSON" >&2
    exit 1
  fi
else
  echo
  echo "[1/4] parser            running (Unstructured API — several minutes)..."
  uv run python -m xrag.cli parser \
    --config "$PARSE_CONFIG" \
    --output-dir "$F1_DOC_DIR"
  if [[ ! -f "$PARSED_JSON" ]]; then
    echo "ERROR: parser completed but no output at $PARSED_JSON" >&2
    exit 1
  fi
  echo "      → $PARSED_JSON"
fi

# ----------------------------------------------------------------------
# Step 2 — Parser preprocess (element normalization)
# ----------------------------------------------------------------------
echo
echo "[2/4] parser preprocess  running..."
uv run python -m xrag.cli parser preprocess \
  --input "$PARSED_JSON" \
  --output-dir "$F1_DOC_DIR/normalized" \
  --config "$PREPROCESS_CONFIG"
echo "      → $NORMALIZED_JSON"
echo "      → $F1_DOC_DIR/normalized/review.html"

# ----------------------------------------------------------------------
# Step 3 — Chunk prepare (section_table baseline)
# ----------------------------------------------------------------------
echo
echo "[3/4] chunk prepare      running..."
uv run python -m xrag.cli chunk prepare \
  --input "$NORMALIZED_JSON" \
  --output-dir "$F1_DOC_DIR/chunked" \
  --config "$CHUNK_CONFIG"
echo "      → $CHUNKS_JSON"

# ----------------------------------------------------------------------
# Step 4 — Chunk review HTML (sanity-check artifact)
# ----------------------------------------------------------------------
echo
echo "[4/4] chunk review       generating HTML..."
uv run python -m xrag.cli chunk review \
  --input "$CHUNKS_JSON" \
  --output "$F1_DOC_DIR/chunked/chunks_review.html"

# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------
echo
echo "============================================================"
echo "  DONE"
echo "============================================================"

uv run python - <<PY
import json
from pathlib import Path

paths = {
    "parsed":     Path("$PARSED_JSON"),
    "normalized": Path("$NORMALIZED_JSON"),
    "chunks":     Path("$CHUNKS_JSON"),
}
for name, p in paths.items():
    if not p.exists():
        print(f"  {name:<11s} MISSING ({p})")
        continue
    data = json.loads(p.read_text())
    if isinstance(data, dict):
        n = sum(len(v) if isinstance(v, list) else 0 for v in data.values())
    else:
        n = len(data) if isinstance(data, list) else "?"
    size_mb = p.stat().st_size / 1_000_000
    print(f"  {name:<11s} {n:>5} items  ({size_mb:.2f} MB)  {p}")

print()
print("Next steps:")
print("  • Review chunks visually:")
print(f"      open $F1_DOC_DIR/chunked/chunks_review.html")
print("  • Index into the dev qdrant collection (Step 1 acceptance for the real F-1 doc):")
print("      uv run python -m xrag.cli indexing \\\\")
print(f"        --input $CHUNKS_JSON \\\\")
print("        --config data/dev/ir_document/configs/rag-dev-multi.yml \\\\")
print("        --tenant-id dev")
PY


# uv run python -m xrag.cli parser \
#     --config data/dev/ir_document/configs/parsers/parse-f1-doc.yml

