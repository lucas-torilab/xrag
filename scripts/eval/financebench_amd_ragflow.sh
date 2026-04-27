#!/usr/bin/env bash
# =============================================================================
# Eval: FinanceBench AMD_2022_10K · RAGFlow chunker · simple retrieval · gpt-4.1-mini
#
# Config:   configs/rag-baseline-ragflow.yml
# Dataset:  FinanceBench (filtered to AMD_2022_10K, 7 questions)
# Chunks:   rag_baseline_ragflow collection (165 chunks, ragflow chunker, Chroma)
# Retrieval: simple vector (top_k=5)
# Output:   experiments/eval/rag-baseline-ragflow-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset financebench \
  --filter-doc AMD_2022_10K \
  --config configs/rag-baseline-ragflow.yml \
  --workers 8 \
  --pretty
