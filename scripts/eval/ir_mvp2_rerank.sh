#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 2 + Cohere reranker · 40-Q testset
# Ablation row a of MVP 3 Gap 0 — isolates reranker contribution.
#
# Config:   configs/rag-ir-mvp2-rerank.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc_mvp2_rerank (Qdrant, section_table F2+F3)
# Retrieval: hybrid (top_k=10) + Cohere rerank-v3.5 (candidates=30, top_k=10)
# Generator: gpt-4.1-nano
# Output:   experiments/eval/rag-ir-mvp2-rerank-YYYYMMDD-HHMM/
# Requires: COHERE_API_KEY in env/.env
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-mvp2-rerank.yml \
  --workers 8 \
  --pretty
