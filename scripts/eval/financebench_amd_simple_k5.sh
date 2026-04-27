#!/usr/bin/env bash
# =============================================================================
# Eval: FinanceBench AMD_2022_10K · simple vector retrieval top_k=5 · gpt-4.1-mini
#
# Config:   configs/rag-baseline.yml
# Dataset:  FinanceBench (filtered to AMD_2022_10K, 7 questions)
# Chunks:   rag_baseline collection (153 chunks, section_table, Chroma)
# Retrieval: simple vector (top_k=5)
# Output:   experiments/eval/rag-baseline-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset financebench \
  --filter-doc AMD_2022_10K \
  --config configs/rag-baseline.yml \
  --workers 8 \
  --pretty
