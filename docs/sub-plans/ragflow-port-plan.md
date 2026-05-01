# RAGFlow Port Plan — Implementation Roadmap

Maps every technique in [`docs/ragflow-techniques.md`](../ragflow-techniques.md) onto our provider-based plugin architecture (`xrag/core/<subsystem>/{base,factory,<provider>}.py`). Survey source: `../external/ragflow/`.

- **Ingestion** — plan *all* techniques.
- **Retrieval** — plan *all*, but order by **latency impact** (lowest latency / biggest per-ms win first).

Legend: ✅ already in repo · 🟡 partial · ⬜ not yet · ➕ new subsystem or file.

---

## Phase I — Ingestion (plan all)

### I.1 Document Parsing (subsystem: `xrag/core/parser/`)

Today: `unstructured.py` only. Add one provider file per engine. All share `BaseParser`.

| Technique | Status | Target file | Notes |
|---|---|---|---|
| Unstructured (generic) | ✅ | `parser/unstructured.py` | current default |
| Vision PDF (OCR + layout) | ⬜ | `parser/pdf_vision.py` | wraps PyMuPDF + `vision/layout.py` + `vision/ocr.py`; gated by `pdf.mode: vision` |
| Plain PDF | ⬜ | `parser/pdf_plain.py` | fast path using pdfminer / pypdfium |
| DOCX | ⬜ | `parser/docx.py` | `python-docx` + mammoth fallback |
| Excel / CSV | ⬜ | `parser/spreadsheet.py` | `openpyxl`, multi-sheet, preserve header rows |
| PowerPoint | ⬜ | `parser/pptx.py` | `python-pptx` |
| EPUB | ⬜ | `parser/epub.py` | `ebooklib` |
| Markdown | ⬜ | `parser/markdown.py` | `markdown-it-py`, preserve heading path |
| HTML | ⬜ | `parser/html.py` | `readability-lxml` for main content |
| JSON | ⬜ | `parser/json.py` | flatten with JSONPath config |
| Text | ⬜ | `parser/txt.py` | minimal passthrough |
| MinerU | ⬜ | `parser/mineru.py` | external binary; subprocess wrapper |
| Docling | ⬜ | `parser/docling.py` | pip `docling` |
| PaddleOCR | ⬜ | `parser/paddleocr.py` | GPU optional |
| Resume | ⬜ | `parser/resume.py` | multi-step LLM extraction |
| Figure / image | ⬜ | `parser/figure.py` | VLM description pipeline |

### I.2 Vision / OCR (new subsystem: `xrag/core/vision/`)

Shared primitives used by multiple parsers. Each parser may delegate here.

- ➕ `vision/base.py` — `OcrEngine`, `LayoutAnalyzer`, `TableDetector`, `FigureDescriber` interfaces
- ➕ `vision/ocr_paddle.py`, `vision/ocr_tesseract.py`
- ➕ `vision/layout.py` — PaddleX or ragflow's `layout_recognizer.py` port
- ➕ `vision/table_structure.py` — TSR (Table Transformer or equivalent)
- ➕ `vision/figure_describer.py` — calls VLM (GPT-4o-vision, Qwen-VL) to describe figures

### I.3 Chunking (subsystem: `xrag/core/chunker/`)

Today: `section_token.py` (token-budgeted parent-child, formerly `ragflow.py`), `section_table.py`, `title_hierarchy.py`. Grow to domain + flow variants.

| Technique | Status | Target file |
|---|---|---|
| Token chunker w/ overlap + delimiters | ✅ | `chunker/section_token.py` |
| Section / table chunker | ✅ | `chunker/section_table.py` |
| Hierarchical title chunker | ✅ | `chunker/title_hierarchy.py` |
| Group-by-title chunker | ⬜ | `chunker/title_group.py` |
| Naive / book / paper / laws / manual / qa / presentation / email / resume / picture / audio / one / tag | ⬜ | `chunker/domain/<name>.py` (subpackage) |

Keep domain chunkers in a `domain/` subpackage so the flat `chunker/` root stays readable.

### I.4 Text Enrichment (new subsystem: `xrag/core/enrichment/`)

Runs **after** chunking, **before** embedding. Each enricher returns enriched chunks.

| Technique | Status | Target file |
|---|---|---|
| RAG tokenizer (EN + ZH + fine-grained) | ⬜ | `enrichment/tokenizer.py` |
| Term weighting (IDF) | ⬜ | `enrichment/term_weight.py` |
| Synonym expansion | ⬜ | `enrichment/synonym.py` (shared with query-side) |
| Auto-keyword extraction (LLM) | ✅ | `enrichment/auto_keywords.py` |
| Auto-question generation (LLM) | ✅ | `enrichment/auto_questions.py` |
| Arabic / RTL normalization | ⬜ | `enrichment/normalize.py` |
| Metadata extraction | ⬜ | `enrichment/metadata.py` |
| Tag / label extraction | ⬜ | `enrichment/tag.py` |
| Table-context augmentation | ✅ | `enrichment/table_context.py` |
| Image-context augmentation | ⬜ | `enrichment/image_context.py` |

Expose as an ordered pipeline via config (`enrichment.pipeline: [normalize, tokenizer, term_weight, auto_keywords, ...]`).

Current repo status:

- `xrag/core/enrichment/` exists and is wired into `indexing`.
- Implemented steps follow local RAGFlow sources for `table_context`, `auto_keywords`, and `auto_questions`.
- The repo preserves RAGFlow-compatible enrichment fields: `content_with_weight`, `important_kwd`, `important_tks`, `question_kwd`, and `question_tks`.
- Runnable scenario configs live under `configs/enrichment/`.
- `scripts/enrichment/preview.py` and `scripts/enrichment/show_chunks.py` provide artifact-first inspection of enrichment output without requiring embedding or vector-store writes.
- Query-side fulltext weighting for these fields is not ported yet; current retrieval uses enriched `content_with_weight` where available.

### I.5 Embedding Providers (subsystem: `xrag/core/embedding/`)

Today: `openai.py`. Only add what we have infra for — don't mirror all 27.

| Provider | Status | Target file | Priority |
|---|---|---|---|
| OpenAI | ✅ | `embedding/openai.py` | — |
| Azure OpenAI | ⬜ | `embedding/azure_openai.py` | high |
| Ollama (local) | ⬜ | `embedding/ollama.py` | high |
| TEI (local HF) | ⬜ | `embedding/tei.py` | high |
| Cohere | ⬜ | `embedding/cohere.py` | medium |
| Voyage | ⬜ | `embedding/voyage.py` | medium |
| Jina | ⬜ | `embedding/jina.py` | medium |
| Bedrock / Gemini / Mistral / NVIDIA / Xinference | ⬜ | as needed | low |

### I.6 Doc / Vector Stores (subsystem: `xrag/core/vector_store/`)

Today: `chroma.py`. Add full-text-capable backends to unlock hybrid retrieval server-side.

| Backend | Status | Target file | Notes |
|---|---|---|---|
| Chroma | ✅ | `vector_store/chroma.py` | dense only |
| Elasticsearch | ⬜ | `vector_store/elasticsearch.py` | dense + BM25 in one store |
| OpenSearch | ⬜ | `vector_store/opensearch.py` | ES-compatible |
| Infinity | ⬜ | `vector_store/infinity.py` | fast native hybrid |
| OceanBase | ⬜ | `vector_store/oceanbase.py` | low priority |
| Redis cache | ⬜ | `vector_store/redis_cache.py` | not a store — cache wrapper |

### I.7 Graph / Hierarchical Indexing (new subsystem: `xrag/core/graph_index/` + `xrag/core/raptor/`)

Built during `indexing` pipeline after chunking.

- ➕ `graph_index/base.py` — `GraphIndexer` interface
- ➕ `graph_index/extractor.py` — entity + relationship extraction (LLM)
- ➕ `graph_index/entity_resolution.py` — dedupe / merge
- ➕ `graph_index/leiden.py` — community detection (`networkx` + `graspologic` Leiden)
- ➕ `graph_index/community_reports.py` — LLM summaries per community
- ➕ `graph_index/mind_map.py` — hierarchical mind maps
- ➕ `graph_index/entity_embedding.py` — embed nodes/edges
- ➕ `graph_index/light.py` — cheap variant (skip communities)
- ➕ `raptor/raptor.py` — UMAP + GMM + recursive summary tree
- ➕ Shared LLM / embedding call cache in `core/common/llm_cache.py`

Persist graph + raptor tree as artifacts alongside chunk index.

---

## Phase II — Retrieval (plan all, ordered by latency impact)

Priority tiers reflect per-query added latency relative to the baseline retrieve → rerank → generate path.

### II.A — P0 Low-latency wins (µs–ms; no extra LLM calls)

Add these first — they improve recall/precision at near-zero latency cost.

| Technique | Target file | Notes |
|---|---|---|
| RAG tokenizer (EN + ZH + fine-grained) | `xrag/core/retrieval/query/tokenizer.py` | shared with ingestion enrichment |
| Term weighting (IDF) on query | `xrag/core/retrieval/query/term_weight.py` | reuse enrichment corpus IDF |
| Synonym expansion on query | `xrag/core/retrieval/query/synonym.py` | shared with ingestion |
| FulltextQueryer field boosting | `xrag/core/retrieval/query/fulltext.py` | title / content / auto_questions boosts |
| Metadata / tag / doc-id filtering | `xrag/core/retrieval/filters.py` | pre-filter before dense search |
| Dense vector search | ✅ `retrieval/simple.py` | — |
| BM25 + dense hybrid (RRF) | ✅ `retrieval/hybrid.py` | already done |
| Multi-document aggregation | `xrag/core/retrieval/aggregate.py` | group-by doc_id after fusion |
| `kb_prompt` — chunk → prompt formatter | `xrag/core/generation/prompts/kb_prompt.py` | |
| Citation instructions | `xrag/core/generation/prompts/citation.py` | |
| `full_question` — history-aware rewrite (heuristic, no LLM) | `xrag/core/retrieval/query/full_question.py` | heuristic first, LLM optional |
| `message_fit_in` — token-budget truncation | `xrag/core/generation/token_budget.py` | |
| Structured answer formatting | `xrag/core/generation/format.py` | markdown / JSON post-processor |

### II.B — P1 Medium latency (+1 model call, ~50–500ms)

Add once P0 is stable.

| Technique | Target file | Latency |
|---|---|---|
| Reranker subsystem (new) | ➕ `xrag/core/reranker/{base,factory}.py` | single rerank call |
| Reranker — Cohere | `xrag/core/reranker/cohere.py` | ~100ms |
| Reranker — Jina | `xrag/core/reranker/jina.py` | ~100ms |
| Reranker — Voyage | `xrag/core/reranker/voyage.py` | ~100ms |
| Reranker — local TEI / HuggingFace | `xrag/core/reranker/tei.py` | ~GPU-bound |
| Reranker — NVIDIA / Together / Silicon Flow | as needed | |
| Cross-language query translation | `xrag/core/retrieval/query/cross_language.py` | 1 LLM call |
| Multi-query generation | `xrag/core/retrieval/query/multi_query.py` | 1 LLM call, parallel retrievals |
| Memory integration (chat history) | `xrag/core/generation/memory.py` | |
| Vision LLM figure description (retrieval-time) | `xrag/core/generation/figure_describe.py` | VLM call |

### II.C — P2 High latency / complex (multi-step, multi-call)

Advanced modes behind explicit opt-in.

| Technique | Target file | Latency |
|---|---|---|
| Knowledge-graph search | `xrag/core/retrieval/graph_search.py` | depends on store |
| KG query rewrite | `xrag/core/retrieval/query/kg_rewrite.py` | 1 LLM call |
| Entity-type sampling | `xrag/core/retrieval/query/entity_types.py` | |
| RAPTOR tree retrieval | `xrag/core/retrieval/raptor.py` | tree traversal |
| Tree-structured decomposition + iterative retrieval | `xrag/core/retrieval/tree_decompose.py` | N × (LLM + retrieve) |
| Sufficiency check | `xrag/core/retrieval/sufficiency.py` | 1 LLM call per iter |
| Deep research loop | `xrag/core/retrieval/deep_research.py` | depth × above |
| Self-reflection / correction | `xrag/core/generation/reflect.py` | 1–2 LLM calls |
| Multi-turn refinement | `xrag/core/generation/refine.py` | 1 LLM call |
| Related-question generation | `xrag/core/generation/related_questions.py` | 1 LLM call |
| Internet search (Tavily) | `xrag/core/retrieval/internet.py` | external API |

### II.D — Generation providers (`xrag/core/generation/`)

Today: `openai.py`. Add as needed, same pattern as embeddings.

High: Azure, Ollama, Anthropic, Gemini. Medium: Mistral, Cohere, Together. Low: the rest.

TTS and seq2txt are out-of-scope for the text RAG path — skip unless a downstream task needs them.

---

## Phase III — Agentic RAG (optional, gated)

Out of scope for the immediate port; track as future work.

- Component-based workflow canvas → evaluate whether to adopt an existing framework (LangGraph) rather than building.
- Tool calls, loops, HIL interrupts, code sandbox, MCP integration.

---

## Phase IV — Cross-cutting infrastructure

Add in parallel with Phase I/II.

| Technique | Status | Target file |
|---|---|---|
| Langfuse / LangSmith tracing | ✅ | `xrag/core/tracing/` |
| Chunk feedback loop | ⬜ | `xrag/core/feedback/{base,sqlite}.py` |
| LLM / embedding response cache | ⬜ | `xrag/core/common/llm_cache.py` (SQLite/disk) |
| Token accounting | 🟡 | extend `xrag/core/tracing/` or add `xrag/core/common/token_usage.py` |

---

## Rollout Order (concrete next steps)

1. **Ingestion I.1 + I.3 + I.4** — add PDF/DOCX/HTML/MD parsers, title-hierarchy chunker, enrichment pipeline skeleton with `auto_keywords` + `auto_questions` + `tag`. These directly boost retrieval quality.
2. **Ingestion I.6** — Elasticsearch vector store (enables server-side hybrid, removes in-process BM25 dependency).
3. **Retrieval II.A** — query tokenizer / term weight / synonym / filters / field boosting / aggregation. Pure CPU; wins recall at no latency cost.
4. **Retrieval II.B** — reranker subsystem + Cohere / Jina / local TEI providers. One knob, big quality lift.
5. **Ingestion I.7** — RAPTOR first (single-method, high value). GraphRAG second (heavier, more ops).
6. **Retrieval II.C** — RAPTOR retrieval, then tree decomposition / deep research modes behind `retrieval.mode: deep` flag.
7. **Phase IV** caching + feedback can land at any point; prioritise LLM cache alongside enrichment (cuts re-indexing cost).

## Notes

- Every new provider must read its API key from `get_settings()` (see `CLAUDE.md`). No implicit env-var auto-detection in clients.
- Config schemas in `xrag/config/models.py` expand alongside each subsystem — Pydantic-validated, YAML-driven.
- Each milestone ends with: unit tests in `tests/unit/`, a live CLI run, and a config example in `configs/`.
- Do not mirror every RAGFlow provider. Port patterns (interfaces, factories) and the providers we actually need.
