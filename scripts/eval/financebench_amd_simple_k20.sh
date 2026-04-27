#!/usr/bin/env bash
# =============================================================================
# Eval: FinanceBench AMD_2022_10K · simple vector retrieval top_k=20 · gpt-4.1-mini
#
# Config:   configs/rag-financebench.yml
# Dataset:  FinanceBench (filtered to AMD_2022_10K, 7 questions)
# Chunks:   financebench_amd_2022_10k collection (655 chunks, section_table, Chroma)
# Retrieval: simple vector (top_k=20)
# Output:   experiments/eval/rag-financebench-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset financebench \
  --filter-doc AMD_2022_10K \
  --config configs/rag-financebench.yml \
  --workers 8 \
  --pretty
