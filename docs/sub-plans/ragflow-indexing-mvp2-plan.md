# MVP 2 — Mimic RAGFlow Indexing Architecture

## Summary

MVP 1 (docs/BENCHMARK.md row 06: `section_table` + hybrid k=10 + gpt-4.1-mini)
is our winning pipeline — Recall@10=1.000, fa=0.92, ar=0.85, cp=0.81. It
passes all Phase 1 targets but misses Phase 2 (fa ≥ 0.95, ar ≥ 0.90) by small
margins.

MVP 2 closes the gap by porting RAGFlow's indexing architecture while
**keeping the `section_table` chunker** (the empirical winner). The changes are
infrastructural — not a new chunker.

### Key RAGFlow patterns we adopt

Reading `externals/ragflow/rag/svr/task_executor.py` and `rag/nlp/__init__.py`:

1. **Parents stored but not embedded**: `available_int=0`, no `q_*_vec` vector
2. **Heading prepended to embedding input** (single-vector approximation of
   RAGFlow's `0.1 * title + 0.9 * content` dual-vector)
3. **`question_kwd` replaces content for embedding** when auto_questions ran
4. **Tables**: raw HTML stored in `content_with_weight` (returned to LLM);
   tag-stripped version embedded; long tables row-batched
5. **Rich metadata**: `docnm_kwd`, `important_kwd`, `question_kwd`, `tag_kwd`,
   `position_int`, `doc_type_kwd`

## Target

**MVP 2 vs MVP 1 (section_table + hybrid k=10 + gpt-4.1-mini):**

| Metric | MVP 1 (row 06) | MVP 2 goal | Phase 2 target |
|---|---|---|---|
| Recall@10 | 1.000 | 1.000 (no regression) | ≥ 0.90 |
| Faithfulness | 0.915 | **≥ 0.95** | ≥ 0.95 |
| Answer Relevancy | 0.848 | **≥ 0.90** | ≥ 0.90 |
| Context Precision | 0.806 | ≥ 0.85 | — |
| `table_lookup` faith | 1.000 | ≥ 0.98 (no regression) | — |
| `table_lookup` MRR@10 | 0.546 | **≥ 0.70** | — |
| Retrieval p95 | 1373ms | < 1000ms | < 1000ms |

## Current pipeline — what happens per chunk

### Text chunk
1. `content` = `<heading>\n\n<normalized body text>` (section_table caps at 1500 chars)
2. Indexing embeds `content` via `text-embedding-3-small`
3. Chroma persists `chunk_id`, `content`, `metadata.{doc_id, chunk_type, page_number, heading_path, ...}`
4. Qdrant persists everything (drops only None)
5. BM25 tokenizes `content` via `\w+` word-boundary regex
6. Retrieval returns full chunk dict
7. LLM sees `chunk["content"]`

### Table chunk (reference: `xrag/core/chunker/section_table.py::_build_table_chunk`)
1. `content` = `"Section: X\n\nPre-context:\n...\n\nTable:\n<flattened cell text>\n\nPost-context:\n..."`
2. Side fields: `table_html`, `table_text`, **`table_text_markdown` (computed but never used!)**, `pre_text`, `post_text`
3. Embedding sees the whole wrapped `content` — Pre-/Post-context adds noise
4. Chroma **drops** `table_html`, `table_text_markdown`, `pre_text`, `post_text`
5. LLM sees the wrapped `content` — loses column alignment in the flattened table

### Parent chunk (section-type root)
1. `content` = heading path + partial body (section_table caps at 1500 chars)
2. **Embedded and retrievable** → competes with child chunks in top-k results
3. For section_table, 61 parents are stub "heading-only" strings (wasted top-k slots)

## Gaps vs RAGFlow

| Aspect | RAGFlow | Ours | Impact |
|---|---|---|---|
| Parents | stored, `available_int=0`, NO vector | indexed AND retrievable | Stub parents pollute top-k |
| Embed input | `0.1·title + 0.9·content` | raw content only | No location signal in dense embed |
| Tables — LLM view | raw HTML | wrapped flattened text | Column alignment lost → numeric errors |
| Tables — embed view | tag-stripped HTML | noisy `"Section/Pre/Table/Post"` wrapper | Diluted embedding |
| Chroma metadata | all fields preserved (Elasticsearch schema) | hardcoded allowlist drops `table_html`, `table_text_markdown` | LLM-useful fields lost |
| Questions (if auto_questions ran) | `question_kwd` REPLACES content for embed | ignored | No question-boosted retrieval |
| Important keywords | appended to BM25 tokens | ignored | Missed keyword hits |

## Implementation (phased)

### Phase 1 — Structural (must-do)

**P1a. Skip parents at indexing time**
- File: `xrag/pipelines/indexing.py`
- Rule: chunk is a parent iff `chunk.get("child_chunk_ids")` is non-empty
- Add config: `settings.exclude_parents_from_index: bool = True` (opt-out)
- Log: `"Embedding N/M chunks (skipping K parents)"`

**P1b. Heading prepend for embed text**
- File: `xrag/pipelines/indexing.py` — new helper:
  ```python
  def _build_embed_text(chunk: dict) -> str:
      # Table chunks: embed clean table_text + heading (no Pre-/Post-wrapper) - P2d
      if chunk.get("chunk_type") == "table":
          body = chunk.get("table_text") or chunk.get("content", "")
      else:
          body = chunk.get("content_with_weight") or chunk.get("content", "")
      # Question-driven embed if enricher ran (P2a)
      if chunk.get("question_kwd"):
          return "\n".join(chunk["question_kwd"])
      heading = " > ".join(chunk.get("heading_path", []))
      return f"{heading}\n\n{body}" if heading else body
  ```
- Replaces: `texts = [chunk.get("content_with_weight", chunk.get("content", "")) for chunk in chunks]`

**P1c. Qdrant as default for MVP 2 config**
- File: `configs/rag-ir-mvp2.yml` (new)
- `vector_store.provider: qdrant`, `path: data/qdrant_db`
- Qdrant preserves all non-None fields automatically — rich metadata flows through

### Phase 2 — Leverage existing enrichment + fix tables

**P2a. question_kwd drives embedding** — baked into `_build_embed_text` above.

**P2b. important_kwd boosts BM25**
- File: `xrag/core/retrieval/hybrid.py::_ensure_bm25`
- Change tokenization source to `content + " " + " ".join(chunk.get("important_kwd", []))`

**P2c. LLM sees table markdown, not flattened text** (biggest table win)
- File: `xrag/core/generation/openai.py::_chunks_to_documents`
- When `chunk["chunk_type"] == "table"`:
  - `page_content = chunk.get("table_text_markdown") or chunk.get("content")`
- Adds aligned column structure to the LLM context for numeric queries.

**P2d. Tables embed clean text** — baked into `_build_embed_text` above.

### Phase 3 — Schema alignment

**P3a. Emit RAGFlow field aliases in chunkers**
- `xrag/core/chunker/section_table.py`, `xrag/core/chunker/section_token.py`
- Add to each emitted chunk:
  ```python
  chunk["docnm_kwd"] = doc_id
  chunk["position_int"] = [page_number or 0]  # [page, x0, y0, top, bottom] future
  chunk["tag_kwd"] = [chunk_type]
  chunk["doc_type_kwd"] = "table" if chunk_type == "table" else "text"
  ```

**P3b. Extend Chroma metadata allowlist**
- File: `xrag/core/vector_store/chroma.py::_extract_metadata`
- Add to allowlist: `table_html`, `table_text_markdown`, `pre_text`, `post_text`,
  `doc_type_kwd`, `docnm_kwd`. (Keep JSON-serialization for lists.)
- Qdrant already handles these — Chroma needs explicit allowlisting.

## Files to modify

| Phase | File | Change |
|---|---|---|
| P1a | `xrag/pipelines/indexing.py` | Filter parents before embed |
| P1a | `xrag/config/settings.py` | `exclude_parents_from_index: bool = True` |
| P1b | `xrag/pipelines/indexing.py` | `_build_embed_text` helper |
| P1c | `configs/rag-ir-mvp2.yml` (new) | Section_table + hybrid k=10 + qdrant |
| P1c | `scripts/eval/ir_mvp2.sh` (new) | Eval runner |
| P2b | `xrag/core/retrieval/hybrid.py` | `_tokenize_for_bm25` appends `important_kwd` |
| P2c | `xrag/core/generation/openai.py` | Tables use `table_text_markdown` |
| P3a | `xrag/core/chunker/section_table.py` | Emit RAGFlow alias fields |
| P3a | `xrag/core/chunker/section_token.py` | Emit RAGFlow alias fields |
| P3b | `xrag/core/vector_store/chroma.py` | Extend `_extract_metadata` allowlist |

Tests:
- `tests/unit/test_indexing_pipeline.py` — parent exclusion + heading prepend + table embed text + question_kwd preference
- `tests/unit/test_retrieval_hybrid.py` — `important_kwd` BM25 boost
- `tests/unit/test_generation.py` — tables use `table_text_markdown`
- `tests/unit/test_vector_store.py` — Chroma preserves new metadata fields

## Execution order

1. **P1a + P1b + P3a + P3b** (chunker → indexing → vector store; plumbing first)
2. **P2c** (generation-side table rendering — LLM gets markdown)
3. **P2b** (hybrid BM25 boost — low-risk)
4. **P1c** create `configs/rag-ir-mvp2.yml` + `scripts/eval/ir_mvp2.sh`
5. Re-index section_table chunks into Qdrant collection
6. Run MVP 2 eval via `scripts/eval/ir_mvp2.sh`
7. Compare to MVP 1 (row 06) in `docs/BENCHMARK.md`; add as row 07
8. Bonus: re-run `scripts/eval/ir_baseline_ragflow.sh` — confirms infra fix is
   chunker-agnostic (fa should jump 0.87 → 0.92+)

## Verification

```bash
# Plumbing
make lint && make unit-test

# Index section_table chunks into Qdrant
uv run python -m src.cli indexing \
  --input data/artifacts/ir_document/chunked/chunks.json \
  --config configs/rag-ir-mvp2.yml

# Run MVP 2 eval
scripts/eval/ir_mvp2.sh

# Compile benchmark row
uv run python scripts/eval/compile_benchmark.py --filter rag-ir-mvp2

# Update docs/BENCHMARK.md row 07 with the new numbers
```

Pass/fail gate: MVP 2 faithfulness ≥ 0.95 AND answer_relevancy ≥ 0.90 AND
Recall@10 ≥ 0.95 (no regression). If miss, investigate which Phase 2 change is
over- or under-shooting and tune `top_k` / BM25 weighting.

## Out of scope

- True dual-vector (title + content) embedding — Chroma/Qdrant multi-vector
  requires bigger rewrite; heading-prepend is the accepted approximation
- Auto-generated questions as default (LLM call per chunk at index time — opt-in)
- Row-batching for long tables (our max today is 2333 chars; defer until we
  ingest SEC 10-Ks with 40-row tables)
- Full RAGFlow `content_ltks` / `content_sm_ltks` fine-grained tokenization
- New chunker (section_table stays — MVP 2 is infra-only)
