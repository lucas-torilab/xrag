**State-of-the-Art (SOTA) RAG Solutions for Financial Report Documents (Text + Tables) in English (as of April 2026)**

Financial reports (e.g., SEC 10-K/10-Q filings, earnings releases) are notoriously challenging for standard RAG due to:
- Dense narrative text mixed with complex, multi-page tables (income statements, balance sheets, cash flows).
- Layout issues in PDFs (spanning tables, footnotes, cross-references).
- Need for precise numerical reasoning (ratios, year-over-year comparisons, aggregations) that pure vector retrieval + LLM often hallucinates on.

SOTA approaches solve this via **multimodal parsing** (text + structured tables), **hierarchical/hybrid retrieval**, **specialized table handling** (HTML/JSON/SQL preservation), and **hybrid symbolic-neural reasoning**. All major benchmarks (FinQA, FinanceBench, HeteQA, REAL-MM-RAG) and production systems focus on English-language U.S. filings.

### 1. Core Ingestion / Parsing Layer (Foundational for Any SOTA Pipeline)
The biggest bottleneck is accurate PDF-to-structured extraction. **Unstructured.io** (with LlamaIndex or LangChain) is the practical industry standard for financial documents.

- **Why SOTA?** It uses layout-aware + vision models to partition documents into semantic elements (NarrativeText, Table, Title, etc.). Tables are extracted as clean **HTML** (preserving rows, headers, formatting) instead of flattened text.
- **Table handling**: Tables stay intact as single chunks or with LLM-generated natural-language summaries/captions for better embedding/retrieval. Avoids breaking relational context.
- **Integration**: Feed HTML tables + text chunks into a vector DB (e.g., Pinecone, Qdrant, pgvector, KDB.AI). Use metadata filtering (element_type="Table" vs "Narrative").
- **Real-world examples**: Meta earnings reports, 10-K analysis pipelines. Many 2025 tutorials benchmark it against naive PDFPlumber/PyMuPDF and show superior retrieval accuracy on table-heavy finance docs.
- **Alternatives**: MinerU (open-source vision parser) or vision-guided chunking with multimodal LLMs (e.g., quantized LLaVA or GPT-4o-mini for page-as-image processing).

**Recommended starter pipeline (production-ready)**:
1. Unstructured.io → partition PDF into elements.
2. Tables → HTML + LLM summary; Text → semantic chunks (512–1024 tokens with overlap).
3. Embed with modality-aware models (e.g., text-embedding-3-large or BGE).
4. Store in vector DB with metadata (page, section, element_type, source_table_id).

This alone beats naive text-only RAG by a large margin on table-heavy financial QA.

### 2. Academic/Research SOTA Frameworks (2025–2026)
These papers target exactly English financial reports and set new benchmarks on FinQA/FinanceBench.

| Framework | Date | Key Innovation | Table + Text Handling | Performance (FinQA / FinanceBench) | Open-Source / Notes |
|-----------|------|----------------|-----------------------|------------------------------------|---------------------|
| **HierFinRAG** | Feb 2026 | Hierarchical multimodal RAG with Table-Text Graph Neural Network (TTGNN) + Symbolic–Neural Fusion | Heterogeneous graph (nodes: paragraphs, sections, tables, cells; edges: semantic, structural, accounting, cross-ref). Preserves full document hierarchy. | **82.5% EM** on FinQA (+6.5% over GPT-4o Code Interpreter). 74% on FinanceBench. 40% fewer tokens, 3.5× faster than agentic. | Yes (GitHub: vinhqdang/HierFinRAG). Best overall SOTA for joint text-table reasoning. |
| **MultiFinRAG** | Jun 2025 | Optimized multimodal extraction + tiered fallback retrieval | Multimodal LLM (quantized open-source) converts table/figure images → structured JSON + concise text summaries. Modality-aware embeddings + dynamic escalation (text → text+table → full multimodal). | +19% accuracy vs. ChatGPT-4o on complex multimodal financial QA. | Commodity hardware friendly. Excellent for figures + tables in earnings decks. |
| **FinSage** | Apr/May 2025 | Multi-aspect RAG with Financial Filings Pre-processing (FFP) | PDF parsing → chunk-level metadata. Tables/figures → LLM-generated textual narratives (captions + key trends). Unified vector DB. | Strong multi-aspect QA (business, financial status, regulatory). | Focuses on metadata-driven retrieval across thousands of filings. |
| **TableRAG** | Jun 2025 | Hybrid text + SQL RAG | Tables stored as relational DB (MySQL/Postgres) with schema mapping. Iterative: query decomposition → text retrieval → SQL execution → compositional generation. | SOTA on HeteQA (heterogeneous docs) and HybridQA/WikiTQ. Excels at multi-hop numerical + textual reasoning. | Perfect for finance (ratios, aggregations). Avoids flattening tables. |

**Common themes in all SOTA**:
- **Hybrid retrieval**: Dense (vector) + sparse (BM25) + metadata + hierarchical (section → paragraph/table → cell).
- **Table-specific reasoning**: Either graph/structural modeling (HierFinRAG) or SQL execution (TableRAG/FinRAG variants) for exact arithmetic.
- **Agentic / routing**: Probabilistic router decides "retrieve text" vs. "run SQL on table" vs. hybrid.
- **Uncertainty awareness**: Emerging (e.g., Bayesian RAG, 2026) adds confidence scores critical for regulatory/financial use.

### 3. Recommended End-to-End English Solution (Practical + SOTA-Level)
For a deployable system today (English SEC/earnings reports):

1. **Ingestion**: Unstructured.io (or MinerU) + LlamaIndex/LangGraph.
2. **Indexing**: Element-aware chunks + table HTML summaries → vector DB (Qdrant/Pinecone) + optional SQL layer for tables (TableRAG style).
3. **Retrieval**: Hybrid + metadata filter + hierarchical (RAPTOR-style or TTGNN-like graph if implementing HierFinRAG).
4. **Reasoning**: Agentic orchestration (LangGraph) or symbolic fusion (route numerical queries to Python/SQL interpreter + LLM).
5. **LLM**: Claude 3.5/4 Sonnet, GPT-4o, or open-source (DeepSeek-V3/Llama-3.1-405B) with structured output.
6. **Eval**: Use FinanceBench / FinQA / custom 10-K test set. Track Exact Match, faithfulness, and token efficiency.

**Open-source starters**:
- HierFinRAG repo (full SOTA implementation).
- LlamaIndex + Unstructured recipes for 10-K/earnings (many public notebooks on Meta/Netflix filings).
- TableRAG-style hybrid (text + SQL) is straightforward to add on top.

**Production tips (2025–2026 best practices)**:
- Use vision-first parsing for scanned/complex PDFs.
- Preserve structure with HTML tables (renderable in UI).
- Add post-retrieval re-ranking and citation/attribution (cell-level in HierFinRAG).
- For scale: Binary quantization + hybrid search reduces costs dramatically.

These approaches (especially HierFinRAG + Unstructured.io backbone) represent the current English-language SOTA for reliable, hallucination-resistant RAG on text + table financial reports. They move far beyond vanilla RAG by explicitly modeling the interplay between narrative and numerical data. 

If you need code snippets, a specific implementation guide (e.g., LlamaIndex + Unstructured + HierFinRAG components), or evaluation on a sample 10-K, let me know!