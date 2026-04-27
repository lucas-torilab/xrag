# Eval Scripts

One-command eval runners for each RAG config in `configs/`. Each script invokes
`rag-cli eval run` with the appropriate dataset, filter, and config. Outputs
auto-organize under `experiments/eval/<config-stem>-YYYYMMDD-HHMM/`.

## Prerequisites

- Chunks indexed into ChromaDB (see `data/chroma_db/`)
- `OPENAI_API_KEY` in `.env`

## IR Document (AVATAR) — matched to FinanceBench configs

Same chunker/retrieval/LLM settings as the FinanceBench configs, but pointed at
the AVATAR IR document. Enables an apples-to-apples comparison on the LLM-generated
40-question testset.

| Script | Config | Chunker | Retrieval | Collection |
|---|---|---|---|---|
| **`ir_mvp1.sh`** | **rag-ir-mvp1.yml** | **section_table** | **hybrid (k=10, rrf_k=60)** | **avatar_comments_doc (MVP 1 best)** |
| `ir_baseline.sh` | rag-ir-baseline.yml | section_table | simple (k=5) | avatar_comments_doc |
| `ir_baseline_ragflow.sh` | rag-ir-baseline-ragflow.yml | ragflow | simple (k=5) | avatar_comments_doc_ragflow |
| `ir_simple_k20.sh` | rag-ir.yml | section_table | simple (k=20) | avatar_comments_doc |
| `ir_hybrid_k5.sh` | rag-ir-hybrid.yml | section_table | hybrid (k=5, rrf_k=60) | avatar_comments_doc |
| `avatar_hybrid.sh` | rag-avatar-eval.yml | section_table | hybrid (k=10, rrf_k=60) | avatar_comments_doc (gpt-4o) |

## FinanceBench AMD_2022_10K

| Script | Config | Chunker | Retrieval | Collection |
|---|---|---|---|---|
| `financebench_amd_simple_k5.sh` | rag-baseline.yml | section_table | simple (k=5) | rag_baseline |
| `financebench_amd_ragflow.sh` | rag-baseline-ragflow.yml | ragflow | simple (k=5) | rag_baseline_ragflow |
| `financebench_amd_simple_k20.sh` | rag-financebench.yml | section_table | simple (k=20) | financebench_amd_2022_10k |
| `financebench_amd_hybrid_k5.sh` | rag-hybrid.yml | section_table | hybrid (k=5, rrf_k=60) | financebench_amd_2022_10k |

## One-time indexing

Most collections are already indexed. The new `avatar_comments_doc_ragflow` collection needs to be created once:

```bash
uv run python -m xrag.cli indexing \
  --input data/artifacts/ir_document/chunked-ragflow/chunks.json \
  --config configs/rag-ir-baseline-ragflow.yml
```

## Usage

```bash
# Run one:
scripts/eval/ir_hybrid_k5.sh

# Run all (IR + FB):
scripts/eval/run_all.sh
```

## Outputs

Each run writes:
- `experiments/eval/<config>-<timestamp>/config.yml` — config snapshot
- `experiments/eval/<config>-<timestamp>/eval_results.json` — aggregate scores
- `experiments/eval/<config>-<timestamp>/per_question.jsonl` — per-question details + latency
- `experiments/eval/<config>-<timestamp>/summary.txt` — human-readable summary
- `experiments/eval/experiments.jsonl` — cross-run log (appended)
