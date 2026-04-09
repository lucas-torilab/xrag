# Production-Grade RAG System for Financial Reports
## Detailed Architecture Plan & Challenge Solutions

---

## Executive Summary

Building a RAG system for financial reports (DOCX/PDF) with dense text + many tables requires solving **6 core challenges** that map directly to the evaluation framework. This plan identifies each challenge, proposes two candidate solutions per challenge, recommends one, and provides step-by-step implementation.

---

## CHALLENGE 1: Document Parsing & Table Extraction

**Problem**: Financial reports like the Neksai Inc. filing contain 20+ complex tables (balance sheets, income statements, cash flows, footnote tables) interleaved with dense narrative text. Standard text extraction destroys table structure, making retrieval of exact numbers impossible.

### Solution A: MinerU + HTML Table Preservation

**Approach**: Use MinerU (OpenDataLab) as the primary parser. It scores 97.5 mAP on layout detection benchmarks, preserves merged cells and nested headers, and outputs tables as HTML — critical for complex financial tables with multi-row headers and currency columns.

- **Pros**: Best table accuracy for financial documents, preserves merged cells, outputs HTML tables (which LLMs parse well), handles multi-column layouts
- **Cons**: AGPL-3.0 license (fine for internal SaaS), slower than alternatives (~0.21 sec/page with GPU), higher GPU memory requirements

### Solution B: Docling (IBM) + TableFormer

**Approach**: Use Docling with its TableFormer model for table structure recognition and DocLayNet for layout analysis. MIT license, integrates natively with LlamaIndex/LangChain.

- **Pros**: MIT license (safe for commercial distribution), faster on CPU (3.1 sec/page), native RAG framework integration, lossless JSON serialization
- **Cons**: Loses column alignment on complex multi-row headers, weaker on deeply nested financial tables

### ✅ Recommendation: **Hybrid — MinerU primary, Docling fallback**

Use MinerU for table-heavy pages (balance sheets, statements) and Docling for narrative sections. A page classifier routes each page to the right parser.

### Implementation Steps

```
Step 1.1  Set up MinerU with GPU (NVIDIA L4+, ~0.21 sec/page)
Step 1.2  Set up Docling as fallback parser
Step 1.3  Build a page-type classifier (table-heavy vs. text-heavy vs. mixed)
          → Simple heuristic: count table elements per page after initial layout detection
Step 1.4  For DOCX files: convert to PDF first via LibreOffice, then parse
          (DOCX native parsing misses visual layout cues)
Step 1.5  Output format: Markdown for text, HTML for tables
Step 1.6  Validate extraction against golden samples:
          - Balance sheet totals must match
          - All footnote table numbers must be extractable
          - Revenue disaggregation tables must have correct row/column mapping
```

---

## CHALLENGE 2: Table-Aware Chunking Strategy

**Problem**: Standard fixed-size chunking (400–512 tokens) splits tables mid-row, destroying the relationship between row headers and values. A question like "What was Neksai's total current assets in 2024?" requires the entire balance sheet table to be in one chunk, but that table may be 800+ tokens.

### Solution A: Structure-Aware Chunking with Table Atomization

**Approach**: Parse the document into semantic units (paragraph blocks, complete tables, list items). Each table becomes one atomic chunk regardless of size. Add contextual headers (document title, section heading, table caption) to each chunk.

```
Chunk types:
  - TEXT_CHUNK: 400-512 tokens, split on paragraph/section boundaries
  - TABLE_CHUNK: entire table as one unit (up to 2000 tokens)
  - TABLE_ROW_CHUNK: for very large tables (>2000 tokens), split by logical
    row groups with full column headers preserved in each chunk
  - HYBRID_CHUNK: paragraph + its immediately following table (for footnote
    context)
```

- **Pros**: Tables are never split mid-row, preserves column-header-to-value relationships, simple to implement
- **Cons**: Large table chunks may dominate context window, uneven chunk sizes complicate batch embedding

### Solution B: Multi-Granularity Indexing (Parent-Child)

**Approach**: Index at two levels simultaneously. "Child" chunks are small (200–256 tokens) for precise retrieval matching. "Parent" chunks are large (1024–2048 tokens) for context delivery to the LLM. When a child chunk is retrieved, swap in its parent for generation.

```
Parent: Full "Balance Sheet" section (table + surrounding text)
  └─ Child: "Total current assets: $13,387,879 (Dec 31, 2024)"
  └─ Child: "Cash: $7,351,900 (Dec 31, 2024)"
  └─ Child: "Digital assets: $2,853,590 (Dec 31, 2024)"
```

- **Pros**: Precise retrieval + complete context, solves the fundamental chunk-size tradeoff (RAGFlow's "structural conflict"), enables multi-hop reasoning
- **Cons**: 2× storage, more complex indexing pipeline, parent-child linking logic

### ✅ Recommendation: **Solution B — Multi-Granularity Indexing**

This directly addresses the evaluation framework's grounding verification (criterion 04) by ensuring gold chunks are retrievable at fine granularity while generation gets full context.

### Implementation Steps

```
Step 2.1  Define chunk hierarchy:
          - Level 0 (Document): full document metadata
          - Level 1 (Section): e.g., "Note 5: Digital Assets" (~1000-2000 tokens)
          - Level 2 (Atomic): individual tables, paragraphs, or table-row groups
            (~200-400 tokens)
Step 2.2  For each table, generate BOTH:
          a) Full table as HTML (parent chunk)
          b) Row-group summaries as natural language (child chunks):
             "As of December 31, 2024, Neksai's cash was $7,351,900 and
              digital assets were $2,853,590"
Step 2.3  Add contextual metadata to every chunk:
          {
            "doc_id": "neksai_10k_2024",
            "section": "Consolidated Balance Sheets",
            "page": 3,
            "chunk_type": "table",
            "fiscal_year": "2024",
            "parent_chunk_id": "balance_sheet_full",
            "entities": ["total_current_assets", "cash", "digital_assets"]
          }
Step 2.4  Store parent-child relationships in metadata for retrieval-time lookup
Step 2.5  Validate: for each gold Q&A pair, verify the answer exists in at
          least one child chunk AND the parent chunk contains sufficient context
```

---

## CHALLENGE 3: Hybrid Retrieval + Reranking

**Problem**: Dense vector search alone misses exact financial terms (e.g., "PCAOB ID:1171", "ASU 2023-08", specific dollar amounts). Sparse search alone misses semantic paraphrases ("profit" vs. "net income"). Financial queries require both.

### Solution A: BM25 + Dense Vectors + Reciprocal Rank Fusion (RRF)

**Approach**: Run BM25 (sparse) and dense embedding search in parallel, fuse results with RRF, then apply a cross-encoder reranker on the top-K fused results.

```
Query → [BM25 Top-100] ──┐
                          ├─ RRF Fusion → Top-50 → Cross-Encoder Reranker → Top-5
Query → [Dense Top-100] ──┘
```

- **Embedding model**: BGE-M3 (multilingual, multi-granularity) or OpenAI text-embedding-3-large
- **Reranker**: Cohere Rerank v3 or fine-tuned BGE-Reranker-v2
- **Pros**: Proven architecture, catches both exact terms and semantic matches, reranking boosts Recall@10 from ~74% to ~89% per Databricks benchmarks
- **Cons**: Higher latency (~1.5s added for reranking 50 docs), requires two index types

### Solution B: Multi-Path Retrieval with HyDE + Query Decomposition (FinSage-style)

**Approach**: Decompose complex queries into sub-queries, generate hypothetical answers (HyDE) for each, retrieve with multiple strategies, expand retrieved chunks with neighbors, then rerank.

```
Query → Query Decomposer → [Sub-query 1, Sub-query 2]
  ├─ Sub-query 1 → HyDE → Dense retrieval
  ├─ Sub-query 1 → BM25 retrieval
  ├─ Sub-query 2 → HyDE → Dense retrieval
  └─ Sub-query 2 → BM25 retrieval
All results → Neighbor expansion → DPO-trained Reranker → Top-K
```

- **Pros**: Handles multi-hop questions (e.g., "What was the YoY change in gross profit margin?"), HyDE bridges vocabulary gap, neighbor expansion recovers split context
- **Cons**: Much higher latency (LLM calls for decomposition + HyDE), more complex, higher cost

### ✅ Recommendation: **Solution A for v1, evolve to Solution B for v2**

Start with the proven BM25+Dense+RRF+Reranker stack (satisfies latency criterion 05). Add query decomposition and HyDE in v2 for complex multi-hop queries.

### Implementation Steps

```
Step 3.1  Set up vector store (Qdrant, Weaviate, or pgvector)
          - Index child chunks with BGE-M3 embeddings (1024-dim)
          - Store parent chunk text alongside for context swap
Step 3.2  Set up BM25 index (Elasticsearch or SQLite FTS5)
          - Index same child chunks
          - Boost financial terms in BM25 config
Step 3.3  Implement RRF fusion:
          score(doc) = Σ 1/(k + rank_i) for each retriever i, k=60
Step 3.4  Add cross-encoder reranker:
          - Cohere Rerank v3 (API, lowest latency) or
          - BGE-Reranker-v2-gemma (self-hosted, no API dependency)
          - Rerank top-50 → select top-5
Step 3.5  Implement metadata pre-filtering:
          - Filter by document, fiscal year, section type BEFORE retrieval
          - Reduces search space, improves precision
Step 3.6  Benchmark retrieval:
          - Recall@5, Recall@10, MRR, nDCG
          - Gold-chunk hit rate (criterion 04)
Step 3.7  (v2) Add query decomposition for multi-hop questions
Step 3.8  (v2) Add HyDE with domain-fine-tuned generator
```

---

## CHALLENGE 4: Generation Quality — Faithfulness & Grounding

**Problem**: The LLM must produce answers that are (a) factually correct (criterion 01), (b) grounded in retrieved chunks (criterion 04), (c) scored well by LLM-as-judge (criterion 02), and (d) gracefully handle unanswerable questions.

### Solution A: Structured Prompt Engineering + Citation Enforcement

**Approach**: Design a strict generation prompt that forces the LLM to cite chunk IDs, refuse when evidence is insufficient, and format numerical answers with exact values.

```python
SYSTEM_PROMPT = """You are a financial analyst assistant. Answer ONLY based on
the provided context. Follow these rules:
1. For numerical questions: provide the EXACT number from the source
2. Cite sources using [chunk_id] format
3. If the context doesn't contain the answer, say "INSUFFICIENT_CONTEXT"
4. For calculations: show the formula and source values
5. Never infer or estimate values not in the context"""
```

- **Pros**: Simple, works with any LLM, easy to validate citations, low latency
- **Cons**: Prompt fragility, LLM may still hallucinate under ambiguous context

### Solution B: Self-RAG / Reflective Generation with Verification Loop

**Approach**: After initial generation, run a verification step: extract all claims from the answer, check each claim against retrieved chunks, flag unsupported claims, and regenerate if needed.

```
Retrieved chunks → LLM generates answer
  → Claim extractor → [claim_1, claim_2, ...]
  → For each claim: NLI check against source chunks
  → If any claim unsupported → regenerate with stricter prompt
  → Return verified answer + grounding scores
```

- **Pros**: Much higher faithfulness, catches hallucinations before output, produces per-claim grounding scores
- **Cons**: 2-3× latency (multiple LLM calls), higher cost, more complex pipeline

### ✅ Recommendation: **Solution A as baseline, add Solution B's verification for high-stakes queries**

Use strict prompting for all queries. For questions flagged as numerical or multi-hop, add the verification loop.

### Implementation Steps

```
Step 4.1  Design generation prompt with:
          - Role: financial analyst
          - Strict grounding rules
          - Citation format requirement
          - Uncertainty handling ("INSUFFICIENT_CONTEXT")
          - Output format: {answer, citations[], confidence, reasoning}
Step 4.2  Implement answer type detection:
          - EXACT_VALUE: "What was total revenue in 2024?" → $45,042,408
          - COMPARISON: "How did revenue change YoY?" → calculation + values
          - EXPLANATION: "What is Neksai's revenue recognition policy?" → text
          - YES_NO: "Does Neksai have deferred tax assets?" → Yes/No + evidence
Step 4.3  For EXACT_VALUE questions:
          - Extract the number from the answer
          - Regex-validate it exists in a retrieved chunk
          - If not found → flag as potential hallucination
Step 4.4  Implement grounding score computation:
          - For each sentence in the answer, compute NLI against source chunks
          - Grounding score = fraction of supported sentences
Step 4.5  (v2) Add Self-RAG loop for low-confidence answers
Step 4.6  LLM selection:
          - GPT-4.1 or Claude Sonnet for generation (balance quality/speed)
          - Smaller model for verification/NLI checks
```

---

## CHALLENGE 5: Latency & Telemetry (Criteria 03 + 05)

**Problem**: TTFT directly impacts scoring. The pipeline must emit full telemetry (TTFT, total latency, token usage, retrieved chunk IDs) with every response. Missing telemetry = penalties.

### Solution A: Streaming Pipeline with Instrumented Middleware

**Approach**: Build the pipeline with streaming from the start. Instrument every stage with timing hooks. Stream the first token as soon as retrieval + prompt construction is done.

```
[Query] → t0
  → Query processing (embed + metadata filter): ~50ms
  → Parallel retrieval (BM25 + Dense): ~100ms
  → RRF fusion: ~10ms
  → Reranking (top-50 → top-5): ~300ms
  → Prompt construction: ~20ms
  → LLM streaming start (TTFT): ~200ms
  ─────────────────────────────────
  Total TTFT target: < 700ms
  → LLM streaming completion: ~2-5s total
```

- **Pros**: Low TTFT, comprehensive telemetry, production-standard
- **Cons**: Streaming adds complexity to error handling

### Solution B: KV-Cache Pre-computation (Block-Attention)

**Approach**: Pre-compute KV caches for all document chunks. At query time, restore cached KV states instead of re-encoding passages, reducing TTFT to near non-RAG levels.

- **Pros**: TTFT approaches non-RAG LLM speeds, massive speedup for repeated document queries
- **Cons**: Requires model-level integration (not API-compatible), high memory for cache storage, research-stage

### ✅ Recommendation: **Solution A — Streaming with telemetry middleware**

Solution B is cutting-edge research (ICLR 2025) but not production-ready for most deployments. Solution A is battle-tested.

### Implementation Steps

```
Step 5.1  Implement telemetry data model:
          {
            "query_id": "uuid",
            "ttft_ms": 680,
            "total_latency_ms": 3200,
            "retrieval_latency_ms": 150,
            "rerank_latency_ms": 310,
            "generation_latency_ms": 2740,
            "input_tokens": 4200,
            "output_tokens": 350,
            "retrieved_chunk_ids": ["chunk_042", "chunk_043", "chunk_107"],
            "reranker_scores": [0.94, 0.87, 0.72],
            "model": "gpt-4.1",
            "timestamp": "2026-04-09T..."
          }
Step 5.2  Instrument each pipeline stage with timing decorators
Step 5.3  Implement streaming response:
          - Use SSE (Server-Sent Events) for web
          - First event: telemetry metadata (chunk IDs, retrieval time)
          - Subsequent events: streamed answer tokens
Step 5.4  Latency optimization:
          - Pre-compute embeddings for common query patterns
          - Cache reranker results for identical retrieval sets
          - Use async/parallel for BM25 + dense retrieval
Step 5.5  Set up latency monitoring dashboard:
          - P50, P95, P99 for TTFT and total latency
          - Alert on TTFT > 1s
Step 5.6  Attach telemetry to EVERY response — no exceptions
          - Middleware enforces telemetry fields before response is sent
          - Missing fields trigger error, not silent omission
```

---

## CHALLENGE 6: Evaluation Framework & Private-Set Robustness (Criteria 01-06)

**Problem**: Must perform well on a private test set with deterministic fact-checking, LLM-as-judge, and grounding verification — without overfitting to a known test set.

### Solution A: Multi-Layer Evaluation with Synthetic Data Augmentation

**Approach**: Build a comprehensive eval suite with multiple question types. Augment with synthetic QA pairs generated from the documents. Test on held-out synthetic sets to simulate private evaluation.

```
Evaluation layers:
  1. Unit tests: deterministic checks (exact number extraction)
  2. Retrieval tests: gold-chunk recall
  3. Generation tests: LLM-as-judge scoring
  4. End-to-end tests: full pipeline with telemetry validation
  5. Stress tests: adversarial/edge-case queries
```

### Solution B: RAGChecker / RAGAS Framework Integration

**Approach**: Use established evaluation frameworks (RAGChecker, RAGAS) that provide standardized metrics for retrieval + generation quality, with built-in LLM-as-judge scoring.

### ✅ Recommendation: **Both — Custom eval suite (A) powered by RAGAS metrics (B)**

### Implementation Steps

```
Step 6.1  Build gold QA dataset from the Neksai financial statements:
          Category 1 — Exact Value (deterministic):
            Q: "What was Neksai's net income for 2024?"
            A: "$5,741,797"
            Gold chunks: [balance_sheet_2024, income_statement_2024]

          Category 2 — Calculation:
            Q: "What was the gross profit margin in 2024?"
            A: "64.1% ($28,851,979 / $45,042,408)"
            Gold chunks: [income_statement_2024]

          Category 3 — Explanation (LLM-judged):
            Q: "How does Neksai recognize revenue from subscription services?"
            A: "Over time within the subscription period..."
            Gold chunks: [note_2_revenue_recognition]

          Category 4 — Multi-hop:
            Q: "Which entity held AI Avatar Japan shares before the reorganization,
               and what was the consideration?"
            A: "Ms. Ayako Miyauchi; total consideration was US$1"
            Gold chunks: [note_1_reorganization]

          Category 5 — Unanswerable:
            Q: "What is Neksai's projected revenue for 2025?"
            A: "INSUFFICIENT_CONTEXT"
            Gold chunks: [] (nothing should be relevant)

Step 6.2  Build 50+ QA pairs across all categories
          - At least 15 exact-value (deterministic)
          - At least 10 calculation
          - At least 10 explanation
          - At least 10 multi-hop
          - At least 5 unanswerable

Step 6.3  Implement evaluation pipeline:
          For each QA pair:
            a) Run full RAG pipeline → get answer + telemetry
            b) Deterministic check (Category 1): exact string/number match
            c) Gold-chunk check: are gold chunk IDs in retrieved_chunk_ids?
               → If not: grounding_score = 0 (criterion 04)
            d) LLM-as-judge score (GPT-4 at temperature=0):
               - Correctness (0-5)
               - Completeness (0-5)
               - Grounding (0-5): is every claim supported by context?
               - Clarity (0-5)
               - Uncertainty handling (0-5): appropriate hedging?
            e) Telemetry validation: all required fields present?
               → Missing any field: penalty (criterion 03)
            f) TTFT scoring (criterion 05)

Step 6.4  Implement CI/CD evaluation gate:
          - Run eval suite on every pipeline change
          - Block deployment if:
            → Exact-value accuracy drops below 90%
            → Gold-chunk recall drops below 85%
            → Average LLM-judge score drops below 3.5/5
            → P95 TTFT exceeds 1.5s
            → Any telemetry fields missing

Step 6.5  Private-set robustness measures:
          - Train on diverse financial report formats (10-K, 10-Q, annual reports)
          - Test with unseen companies and unseen question phrasings
          - Use adversarial augmentation: rephrase questions, use abbreviations,
            ask about implied-but-not-stated facts
          - Never hard-code answers or special-case specific documents
```

---

## FULL SYSTEM ARCHITECTURE

```
┌──────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                         │
├──────────────────────────────────────────────────────────────────┤
│                                                                    │
│  DOCX/PDF → [Page Classifier] → MinerU (tables) / Docling (text) │
│       ↓                                                            │
│  [Structure Parser] → Section tree + table objects                 │
│       ↓                                                            │
│  [Multi-Granularity Chunker]                                       │
│       ├─ Parent chunks (full sections, 1000-2000 tok)              │
│       └─ Child chunks (atomic units, 200-400 tok)                  │
│       ↓                                                            │
│  [Metadata Enricher] → doc_id, section, page, type, entities      │
│       ↓                                                            │
│  [Embedding] → BGE-M3 (child chunks only)                         │
│       ↓                                                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐            │
│  │ Vector Store │  │ BM25 Index  │  │ Metadata Store  │            │
│  │  (Qdrant)   │  │(Elasticsearch│  │  (PostgreSQL)   │            │
│  └─────────────┘  └─────────────┘  └─────────────────┘            │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                        QUERY PIPELINE                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                    │
│  Query → [Telemetry: t0] → [Query Classifier]                     │
│       ↓                                                            │
│  [Metadata Pre-filter] (doc, year, section)                        │
│       ↓                                                            │
│  ┌──────────────────────────┐                                      │
│  │   PARALLEL RETRIEVAL     │                                      │
│  │  BM25 → Top-100          │                                      │
│  │  Dense → Top-100          │                                     │
│  └──────────────────────────┘                                      │
│       ↓                                                            │
│  [RRF Fusion] → Top-50                                             │
│       ↓                                                            │
│  [Cross-Encoder Reranker] → Top-5 child chunks                    │
│       ↓                                                            │
│  [Parent Swap] → Replace child chunks with parent chunks           │
│       ↓                                                            │
│  [Telemetry: retrieval_done]                                       │
│       ↓                                                            │
│  [Prompt Builder] → system prompt + context + query                │
│       ↓                                                            │
│  [LLM Generation — Streaming]                                      │
│       ↓                                                            │
│  [Telemetry: first_token] → TTFT recorded                         │
│       ↓                                                            │
│  [Answer + Citations + Telemetry JSON]                             │
│       ↓                                                            │
│  [Optional: Grounding Verification] → NLI check                   │
│       ↓                                                            │
│  Response to user                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## IMPLEMENTATION ROADMAP

### Phase 1: Foundation (Weeks 1-2)
| Step | Task | Deliverable |
|------|------|-------------|
| 1.1 | Set up MinerU + Docling parsing | Parsed Neksai report with 95%+ table accuracy |
| 1.2 | Build multi-granularity chunker | Parent/child chunk pairs with metadata |
| 1.3 | Set up vector store + BM25 index | Indexed chunks, searchable |
| 1.4 | Basic retrieval pipeline (dense only) | Baseline Recall@5 measurement |

### Phase 2: Retrieval Quality (Weeks 3-4)
| Step | Task | Deliverable |
|------|------|-------------|
| 2.1 | Add BM25 + RRF fusion | Hybrid retrieval with measurable recall lift |
| 2.2 | Add cross-encoder reranker | Reranked results, Recall@5 > 85% |
| 2.3 | Implement metadata pre-filtering | Filtered search by year/section |
| 2.4 | Build gold QA dataset (50+ pairs) | Evaluation dataset with gold chunks |

### Phase 3: Generation & Grounding (Weeks 5-6)
| Step | Task | Deliverable |
|------|------|-------------|
| 3.1 | Design generation prompts by question type | Prompt templates for 5 question categories |
| 3.2 | Implement citation enforcement | Answers with chunk ID citations |
| 3.3 | Add grounding verification | Per-answer grounding scores |
| 3.4 | Implement deterministic fact checking | Exact-value extraction + validation |

### Phase 4: Production Hardening (Weeks 7-8)
| Step | Task | Deliverable |
|------|------|-------------|
| 4.1 | Instrument full telemetry | Every response includes complete telemetry |
| 4.2 | Implement streaming pipeline | TTFT < 700ms target |
| 4.3 | Build CI/CD evaluation gate | Automated eval on every change |
| 4.4 | Adversarial testing + private-set simulation | Robustness report |
| 4.5 | Load testing + latency optimization | P95 latency benchmarks |

---

## TECHNOLOGY STACK

| Component | Primary Choice | Fallback |
|-----------|---------------|----------|
| **PDF/DOCX Parsing** | MinerU (tables) + Docling (text) | LlamaParse (API) |
| **Embeddings** | BGE-M3 (1024-dim, self-hosted) | OpenAI text-embedding-3-large |
| **Vector Store** | Qdrant (hybrid search native) | pgvector + pg_bm25 |
| **BM25 Index** | Elasticsearch | SQLite FTS5 |
| **Reranker** | Cohere Rerank v3 | BGE-Reranker-v2-gemma |
| **LLM (Generation)** | GPT-4.1 (streaming) | Claude Sonnet 4.6 |
| **LLM (Judge)** | GPT-4.1 (temperature=0) | Claude Opus 4.6 |
| **Evaluation** | Custom + RAGAS | RAGChecker |
| **Orchestration** | LangChain / LlamaIndex | Custom Python |
| **Monitoring** | OpenTelemetry + Grafana | Custom logging |

---

## KEY METRICS & TARGETS

| Metric | Target | Evaluation Criterion |
|--------|--------|---------------------|
| Exact-value accuracy | ≥ 92% | 01: Deterministic Fact Checking |
| LLM-judge average score | ≥ 4.0/5.0 | 02: LLM-as-Judge |
| Telemetry completeness | 100% | 03: Mandatory Telemetry |
| Gold-chunk Recall@5 | ≥ 88% | 04: Grounding Verification |
| TTFT P95 | < 800ms | 05: Latency as Metric |
| Private-set accuracy delta | < 5% from dev set | 06: Private-Set Evaluation |

---

## REFERENCES

- **FinSage** (arXiv:2504.14493) — Multi-path retrieval + DPO-trained reranker for financial filings
- **MultiFinRAG** (arXiv:2506.20821) — Multimodal RAG with modality-aware thresholds, +19pp vs GPT-4o
- **Metadata-Driven RAG** (arXiv:2510.24402) — Contextual chunks with LLM-generated metadata on FinanceBench
- **Block-Attention** (ICLR 2025) — KV-cache pre-computation for RAG TTFT optimization
- **GaRAGe** (ACL 2025) — Grounding annotations benchmark for RAG evaluation
- **RAGAS** — Automated RAG evaluation framework
- **MinerU** (OpenDataLab) — 97.5 mAP layout detection, best table extraction
- **Docling** (IBM) — MIT-licensed, TableFormer-powered parsing