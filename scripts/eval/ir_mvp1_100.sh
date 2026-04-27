#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 1 best config · 100-question testset
#
# Config:   configs/rag-ir-mvp1.yml
# Testset:  data/artifacts/ir_document/eval-llm-100/testset.jsonl (100 LLM-gen Qs)
# Chunks:   avatar_comments_doc (153 chunks, section_table, Chroma)
# Retrieval: hybrid (top_k=10, rrf_k=60)
# Generator: gpt-4.1-mini
# Output:   experiments/eval/rag-ir-mvp1-100q-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

STAMP="$(date +%Y%m%d-%H%M)"

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/artifacts/ir_document/eval-llm-100/testset.jsonl \
  --config configs/rag-ir-mvp1.yml \
  --output-dir "experiments/eval/rag-ir-mvp1-100q-${STAMP}" \
  --workers 8 \
  --pretty
