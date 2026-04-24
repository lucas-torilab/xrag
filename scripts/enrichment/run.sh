#!/usr/bin/env bash
# =============================================================================
# Enrichment preview runner
#
# Default input:   data/artifacts/ir_document/chunked/chunks.json
# Default config:  configs/enrichment/table-context.yml
# Default output:  data/artifacts/<run_id>/enriched/<config-name>.json
#
# Usage:
#   scripts/enrichment/run.sh
#   scripts/enrichment/run.sh configs/enrichment/all.yml
#   scripts/enrichment/run.sh configs/enrichment/table-context.yml \
#     data/artifacts/ir_document/chunked/chunks.json table_context table 5
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

trap 'echo "[run] failed"' ERR

CONFIG_PATH="${1:-configs/enrichment/table-context.yml}"
INPUT_PATH="${2:-data/artifacts/ir_document/chunked/chunks.json}"
FEATURE="${3:-all}"
CHUNK_TYPE="${4:-all}"
LIMIT="${5:-5}"

CONFIG_NAME="$(basename "${CONFIG_PATH}" .yml)"
OUTPUT_PATH="$(dirname "${INPUT_PATH}")/../enriched/${CONFIG_NAME}.json"

echo "[run] config=${CONFIG_PATH}"
echo "[run] input=${INPUT_PATH}"
echo "[run] output=${OUTPUT_PATH}"
echo "[run] filter feature=${FEATURE} chunk_type=${CHUNK_TYPE} limit=${LIMIT}"
echo "[run] preview enrichment"

uv run python scripts/enrichment/preview.py \
  --input "${INPUT_PATH}" \
  --config "${CONFIG_PATH}" \
  --output "${OUTPUT_PATH}" \
  --verbose

echo "[run] show enriched chunks"
uv run python scripts/enrichment/show_chunks.py \
  --input "${OUTPUT_PATH}" \
  --feature "${FEATURE}" \
  --chunk-type "${CHUNK_TYPE}" \
  --limit "${LIMIT}"

echo "[run] done"
