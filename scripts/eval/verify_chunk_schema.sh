#!/usr/bin/env bash
# =============================================================================
# Verify the canonical chunk schema (PR #37) is benchmark-neutral end-to-end.
#
# Two cases run sequentially:
#   refresh — clone raw .docx → ingest → regen testset → 2 evals
#   convert — clone baseline run dir → migrate legacy chunks.json → re-index → eval
#
# Each case ends with compare_eval.py against the canonical 1658 baseline. Any
# HARD-tier regression beyond the tolerance band exits non-zero (set -e).
#
# Usage:
#   scripts/eval/verify_chunk_schema.sh              # deterministic-only (fast)
#   scripts/eval/verify_chunk_schema.sh --full-eval  # include RAGAS judge metrics
#
# Requires: OPENAI_API_KEY (and COHERE_API_KEY if reranker flipped on in config)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BASELINE=experiments/eval/rag-ir-mvp3-all-docs-20260426-1658
if [[ ! -d "$BASELINE" ]]; then
  echo "baseline run dir not found: $BASELINE" >&2
  exit 1
fi

REFRESH_LOG=$(mktemp)
CONVERT_LOG=$(mktemp)
trap 'rm -f "$REFRESH_LOG" "$CONVERT_LOG"' EXIT

echo "=== verify_chunk_schema: refresh case ==="
uv run python scripts/eval/verify_chunk_schema_refresh.py "$@" | tee "$REFRESH_LOG"

A_DIR=$(grep '^REFRESH_EVAL_A_DIR=' "$REFRESH_LOG" | cut -d= -f2-)
B_DIR=$(grep '^REFRESH_EVAL_B_DIR=' "$REFRESH_LOG" | cut -d= -f2-)

echo
echo "=== compare: refresh Eval A (strict) ==="
uv run python scripts/eval/compare_eval.py "$BASELINE" "$A_DIR" --tolerance-profile strict

echo
echo "=== compare: refresh Eval B (loose) ==="
uv run python scripts/eval/compare_eval.py "$BASELINE" "$B_DIR" --tolerance-profile loose

echo
echo "=== verify_chunk_schema: convert case ==="
uv run python scripts/eval/verify_chunk_schema_convert.py "$@" | tee "$CONVERT_LOG"

C_DIR=$(grep '^CONVERT_RUN_DIR=' "$CONVERT_LOG" | cut -d= -f2-)

echo
echo "=== compare: convert (tight) ==="
uv run python scripts/eval/compare_eval.py "$BASELINE" "$C_DIR" --tolerance-profile convert

echo
echo "=== verify_chunk_schema: ALL CASES PASS ==="
