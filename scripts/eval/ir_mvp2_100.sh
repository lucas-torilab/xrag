#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 2 · 100-question testset
# (section_table + RAGFlow infra + Qdrant)
#
# Config:   configs/rag-ir-mvp2.yml
# Testset:  data/artifacts/ir_document/eval-llm-100/testset.jsonl (100 LLM-gen Qs)
# Chunks:   avatar_comments_doc_mvp2 (Qdrant, section_table, parents excluded)
# Retrieval: hybrid (top_k=10, rrf_k=60) + important_kwd BM25 boost
# Generator: gpt-4.1-mini, sees table_text_markdown for table chunks
# Output:   experiments/eval/rag-ir-mvp2-100q-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

STAMP="$(date +%Y%m%d-%H%M)"

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm-100/testset.jsonl \
  --config configs/rag-ir-mvp2.yml \
  --output-dir "experiments/eval/rag-ir-mvp2-100q-${STAMP}" \
  --workers 8 \
  --pretty
