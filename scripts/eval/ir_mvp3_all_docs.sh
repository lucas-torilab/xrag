#!/usr/bin/env bash
# =============================================================================
# Eval: IR document · MVP 3 target stack · multi-doc 87-Q testset
# Mode: deterministic-only (no --full-eval → fast inner-loop, no RAGAS spend)
#
# Stack: MVP 2 + enrichment (auto_keywords, auto_questions) +
#        exclude_parents_from_index + retrieval dedup_family + hybrid top_k=10.
# Reranker is OFF by default in the config (BENCHMARK row 02 finding); flip
# enable: true in the YAML for promotion-grade runs.
#
# Config:   configs/rag-ir-mvp3-all-docs.yml  (f1-doc + pj-doc, shared collection)
# Testset:  data/dev/ir_document/eval-llm-50-multi/testset.jsonl  (87 LLM-gen Qs)
# Chunks:   ir_document_mvp3_all_docs (Qdrant @ data/dev/ir_document/qdrant_db)
# Output:   experiments/eval/rag-ir-mvp3-all-docs-YYYYMMDD-HHMM/
# Reports:  ret_hit, recall_at_10, MRR@10, num_match, latency_p95.
#           RAGAS fa/ar/cp are NOT computed (no --full-eval); BENCHMARK.md
#           rows from this script render those columns as "—". Add
#           --full-eval to promote.
# Requires: OPENAI_API_KEY in env/.env
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

uv run python -m xrag.cli eval run \
  --dataset testset \
  --input data/dev/ir_document/rag-ir-mvp3-all-docs_20260426T155109Z_0c6211a1/eval/testset.jsonl \
  --config configs/rag-ir-mvp3-all-docs.yml \
  --workers 8 \
  --pretty
