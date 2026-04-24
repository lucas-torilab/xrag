# Ragie RAG Techniques — Reference for Our Pipeline

Survey of production RAG techniques from [Ragie](https://docs.ragie.ai), a managed RAG-as-a-service
platform claiming 99.4% recall accuracy. Extracted 2026-04-20.

## Pipeline Stages & Techniques

### 1. Parsing & Extraction

- **Multi-format normalization**: PDFs, DOCX, HTML, images, audio, video
- **Processing modes**:
  - `hi_res` — extracts images + tables (comparable to our Unstructured `hi_res_partition`)
  - `fast` — text-only, no table extraction
  - `agentic_ocr` — LLM-powered OCR (early access, likely best for complex table layouts)
- **Multimodal**: extracts semantic data from embedded images within documents

**Gap in our pipeline**: We use `hi_res_partition` which produces corrupted table text
(e.g., `"© 71.75"`, `"PART Il RrigriiiRBREEEREEBER"`). Table normalization exists in our
preprocess stage but is currently **disabled**. Ragie likely handles this internally.

---

### 2. Chunking

- **Type-specific strategies**: different chunking logic per content type
  - Table chunking preserves tabular context
  - Text chunking respects section boundaries
  - "Segments content into logically grouped chunks"
- **Table chunking**: tables kept as coherent chunks with surrounding context

**Gap in our pipeline**: Our `section_table` chunker has **no max chunk size**. Text
chunks reach 5,306 chars, table chunks reach 3,787 chars. No overflow splitting or
overlap between chunks.

---

### 3. Indexing — Three Index Types

| Index | Purpose | Status in our pipeline |
|---|---|---|
| **Vector index** | Semantic similarity via high-dim embeddings (3072 dims) | Have (1536 dims, text-embedding-3-small) |
| **Keyword index** | BM25/keyword matching for exact terms | Have (rank_bm25 in hybrid retriever) |
| **Summary index** | LLM-generated document summaries → vectors for doc-level retrieval | **Missing** |

**Summary index detail**: For each document, Ragie creates a detailed LLM summary
(supports files up to 1M tokens), embeds it with 3072-dim vectors, and stores alongside
metadata. At retrieval time, when `max_chunks_per_document` is set, it first retrieves
top documents by summary similarity, then extracts chunks from each. This prevents
top_k from being dominated by a single document.

**Gap in our pipeline**: No summary index. With 84 documents in FinanceBench, our
retriever could return all 5 chunks from a single irrelevant document. Summary-level
retrieval would route to the right document first, then retrieve within it.

---

### 4. Retrieval

- **Hybrid search**: combines semantic + keyword retrieval (we have this via RRF)
- **Reranking**: LLM-based reranking post-retrieval (`rerank: true` parameter)
- **Metadata pre-filtering**: filter by metadata **before** retrieval (guaranteed top_k if results exist)
- **Partition-scoped keyword indexing**: keyword frequencies computed per partition (e.g., legal vs support docs), so IDF is domain-appropriate
- **`max_chunks_per_document`**: limits per-doc results for source diversity (uses summary index)
- **`recency_bias`**: preference for newer documents

**Gaps in our pipeline**:
1. **Reranker** — we don't have one. This is the biggest retrieval quality gap.
2. **Per-document chunk limit** — we don't cap chunks per doc. A single large doc can dominate results.
3. **Partition-scoped IDF** — our BM25 uses global term frequencies. Domain-mixing hurts IDF quality.

---

### 5. Entity Extraction (Instructions)

- Define `prompt` + `entity_schema` (JSON schema) → LLM extracts structured data from chunks or full docs
- Applied automatically on document create/update
- Two scopes: `chunk`-level (fine-grained) or `document`-level (full-doc analysis)
- Extracted entities queryable via API

**Comparable in our pipeline**: our template dataset generator does rule-based entity
extraction from table HTML. Ragie's approach is LLM-powered and more flexible.

---

### 6. Metadata & Filtering

- Pre-filter with `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`
- Combinable with `$and` / `$or`
- Pre-filter guarantees top_k results (unlike post-filter)
- Max 1,000 metadata values per document

**Gap in our pipeline**: no metadata filtering in retrieval. We could filter by
`doc_id`, `chunk_type`, or `page_number` but don't. For multi-doc FinanceBench,
we'd need doc-level filtering to scope retrieval to the right document.

---

## Techniques We Should Adopt (Priority Order)

### Must-have for full FinanceBench benchmark

| # | Technique | Why | Effort |
|---|---|---|---|
| 1 | **Enable table normalization** | Corrupted numbers break everything downstream | Config change |
| 2 | **Reranker** | Our context_precision is 0.39 (best run). Reranking is the standard fix | ~100 lines + dependency |
| 3 | **Max chunk size with split** | 5K-char chunks degrade embedding quality | ~50 lines |
| 4 | **Doc-level routing** | 84 docs in one collection — need to route to right doc first | ~100 lines or metadata filter |

### Nice-to-have

| # | Technique | Why |
|---|---|---|
| 5 | **Summary index** | Document-level retrieval prevents single-doc domination |
| 6 | **Partition-scoped BM25** | Better IDF per document type (10-K vs earnings) |
| 7 | **Metadata pre-filter** | Scope retrieval by doc_type, company, fiscal_year |
| 8 | **Agentic OCR** | Better table extraction than hi_res_partition |
| 9 | **Entity extraction via LLM** | Replace rule-based template generator |

---

## Architecture Comparison

```
                    Ragie                              Our Pipeline
                    ─────                              ────────────
Parse           Built-in (hi_res/agentic_ocr)     Unstructured API (hi_res_partition)
Preprocess      Built-in (table norm)             Code exists but DISABLED
Chunk           Type-specific strategies          section_table / section_token / title_hierarchy (no size cap)
Embed           3072-dim vectors                  1536-dim (text-embedding-3-small)
Index           Vector + Keyword + Summary        Vector + Keyword (no summary)
Retrieve        Hybrid + Rerank + Metadata        Hybrid BM25+vec RRF (no rerank)
Generate        BYO (retrieval-only API)          LCEL chain (gpt-4.1-mini)
Evaluate        —                                 RAGAS + deterministic metrics
Trace           —                                 LangSmith / LangFuse
```
