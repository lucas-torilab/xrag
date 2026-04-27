#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · simple vector retrieval top_k=5 · gpt-4.1-mini
#
# Config:   configs/rag-ir-baseline.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc (153 chunks, section_table, Chroma)
# Retrieval: simple vector (top_k=5)
# Output:   experiments/eval/rag-ir-baseline-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-baseline.yml \
  --workers 8 \
  --pretty
