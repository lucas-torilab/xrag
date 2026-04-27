#!/usr/bin/env bash
# =============================================================================
# Eval: AVATAR ir_document · hybrid retrieval (BM25+vec RRF) · gpt-4o
#
# Config:   configs/rag-avatar-eval.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc (153 chunks, section_table, Chroma)
# Retrieval: hybrid (top_k=10, rrf_k=60)
# Output:   experiments/eval/rag-avatar-eval-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-avatar-eval.yml \
  --workers 8 \
  --pretty
