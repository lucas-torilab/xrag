#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 1 best config
#
# Config:   configs/rag-ir-mvp1.yml
# Testset:  data/artifacts/ir_document/eval-llm/testset.jsonl (40 LLM-gen Qs)
# Chunks:   avatar_comments_doc (153 chunks, section_table, Chroma)
# Retrieval: hybrid (top_k=10, rrf_k=60)
# Generator: gpt-4.1-mini
# Output:   experiments/eval/rag-ir-mvp1-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm/testset.jsonl \
  --config configs/rag-ir-mvp1.yml \
  --workers 8 \
  --pretty
