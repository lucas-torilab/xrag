#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 2 (section_table + RAGFlow infra + Qdrant)
#
# Config:   configs/rag-ir-mvp2.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc_mvp2 (Qdrant, section_table, parents excluded)
# Retrieval: hybrid (top_k=10, rrf_k=60) + important_kwd BM25 boost
# Generator: gpt-4.1-mini, sees table_text_markdown for table chunks
# Output:   experiments/eval/rag-ir-mvp2-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-mvp2.yml \
  --workers 8 \
  --pretty
