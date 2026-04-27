#!/usr/bin/env bash
# =============================================================================
# Eval: FinanceBench AMD_2022_10K · hybrid retrieval (BM25+vec RRF) · gpt-4.1-mini
#
# Config:   configs/rag-hybrid.yml
# Dataset:  FinanceBench (filtered to AMD_2022_10K, 7 questions)
# Chunks:   financebench_amd_2022_10k collection (655 chunks, section_table, Chroma)
# Retrieval: hybrid (top_k=5, bm25_candidates=50, vector_candidates=50, rrf_k=60)
# Output:   experiments/eval/rag-hybrid-YYYYMMDD-HHMM/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset financebench \
  --filter-doc AMD_2022_10K \
  --config configs/rag-hybrid.yml \
  --workers 8 \
  --pretty
