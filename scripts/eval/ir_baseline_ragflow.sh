#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · RAGFlow chunker · simple retrieval · gpt-4.1-mini
#
# Config:   configs/rag-ir-baseline-ragflow.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc_ragflow (ragflow chunker, Chroma)
# Retrieval: simple vector (top_k=5)
# Output:   experiments/eval/rag-ir-baseline-ragflow-YYYYMMDD-HHMM/
#
# Requires pre-indexed ragflow chunks:
#   uv run python -m xrag.cli indexing \
#     --input data/artifacts/ir_document/chunked-ragflow/chunks.json \
#     --config configs/rag-ir-baseline-ragflow.yml
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-baseline-ragflow.yml \
  --workers 8 \
  --pretty
