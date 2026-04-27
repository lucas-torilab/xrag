#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · hybrid retrieval (BM25+vec RRF) top_k=5 · gpt-4.1-mini
#
# Config:   configs/rag-ir-hybrid.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc (153 chunks, section_table, Chroma)
# Retrieval: hybrid (top_k=5, bm25_candidates=50, vector_candidates=50, rrf_k=60)
# Output:   experiments/eval/rag-ir-hybrid-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-hybrid.yml \
  --workers 8 \
  --pretty
