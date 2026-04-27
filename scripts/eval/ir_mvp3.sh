#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 3 target stack · 40-Q testset
#
# Stack: MVP 2 + Cohere rerank-v3.5 + enrichment (table_context, auto_keywords,
# auto_questions) + exclude_parents_from_index + retrieval dedup_family.
#
# Config:   configs/rag-ir-mvp3.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc_mvp3 (Qdrant, section_table F2+F3, no parents)
# Retrieval: hybrid → dedup_family → Cohere rerank-v3.5 → top_k=10
# Generator: gpt-4.1-nano
# Output:   experiments/eval/rag-ir-mvp3-YYYYMMDD-HHMM/
# Requires: OPENAI_API_KEY, COHERE_API_KEY in env/.env
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

# Gap 0c: RAGFlow-style parent exclusion at index time.
export EXCLUDE_PARENTS_FROM_INDEX=true

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-mvp3.yml \
  --workers 8 \
  --pretty
