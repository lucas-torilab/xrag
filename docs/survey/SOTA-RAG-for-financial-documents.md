# The senior engineer's complete guide to SOTA RAG for financial documents

**RAG for financial documents has evolved far beyond simple retrieve-and-read pipelines.** The current state of the art (2025–2026) combines modular architectures, agentic orchestration, vision-language retrieval, and domain-specific embeddings to achieve **98.7% accuracy on financial benchmarks** — up from 19% with naive approaches just two years ago. This guide walks you from zero RAG knowledge to a production-grade system for 10-Ks, earnings reports, and SEC filings, covering every layer of the stack with specific tools, papers, and code.

As a senior AI engineer, you already understand LLMs. RAG adds a critical capability: grounding generation in your proprietary documents rather than parametric knowledge. For financial documents — dense with tables, cross-references, regulatory jargon, and temporal data — this is especially challenging. The guide is structured to mirror how you'll actually build: architectures first, then parsing, embeddings, retrieval, evaluation, and finally a concrete 12-week roadmap.

---

## 1. The RAG architecture landscape has three generations

The field has evolved through three paradigms, taxonomized in the landmark paper **"Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks"** (Gao et al., arXiv:2407.21059, July 2024).

**Naive RAG** follows a rigid Index → Retrieve → Generate pipeline. Documents are chunked, embedded, stored in a vector database, and the top-k chunks matching a query go to the LLM. This fails on financial documents because it misses cross-references, destroys table structure, and cannot perform multi-step reasoning.

**Advanced RAG** adds pre-retrieval optimization (query rewriting, HyDE, metadata filtering) and post-retrieval processing (re-ranking, context compression). It still follows a fixed linear pipeline but addresses the most obvious failure modes. Most production systems today operate at this level.

**Modular RAG** — the current SOTA paradigm — treats both previous generations as special cases. It introduces independent, reconfigurable modules (Search, Memory, Fusion, Routing, Predict, Task Adapter) orchestrated as computational graphs. This enables iterative, recursive, and adaptive retrieval patterns essential for complex financial queries like "How did Apple's gross margin trend compare to Microsoft's over the last three fiscal years?"

### Key architectures you should know

**Graph RAG** builds knowledge graphs from documents, then retrieves over graph structure rather than (or alongside) vector similarity. Microsoft's GraphRAG (github.com/microsoft/graphrag, v2.7.0, **~29.8k GitHub stars**) extracts entities and relationships via LLM, performs Leiden community detection, and generates hierarchical community summaries. It scored **72–83% comprehensiveness** where baseline vector RAG scored 0% on global queries. **LightRAG** (github.com/HKUDS/LightRAG, EMNLP 2025) offers a lighter alternative with dual-level retrieval (entity/relationship + themes/topics) and incremental updates. **LazyGraphRAG** (Microsoft, Nov 2024) eliminates upfront indexing costs entirely while outperforming all methods at 4% of GraphRAG's query cost.

**Self-RAG** (arXiv:2310.11511, ICLR 2024 Oral) trains a single model to adaptively decide when to retrieve using special reflection tokens (Retrieve, ISREL, ISSUP, ISUSE). It outperforms ChatGPT on open-domain QA by self-correcting during generation.

**CRAG (Corrective RAG)** (arXiv:2401.15884) adds a retrieval evaluator that scores document quality as Correct/Incorrect/Ambiguous and triggers web search as fallback. It's a plug-and-play module for any RAG pipeline.

**Adaptive RAG** (arXiv:2403.14403, NAACL 2024) uses a classifier to route queries by complexity: simple queries skip retrieval entirely, moderate queries use single-step retrieval, and complex queries trigger multi-hop iterative retrieval.

**RAPTOR** (arXiv:2401.18059, ICLR 2024) recursively clusters and summarizes chunks into a hierarchical tree, enabling retrieval at different abstraction levels. Coupled with GPT-4, it improved the QuALITY benchmark by **20% absolute accuracy**. This maps naturally to 10-K structure: company overview → segment analysis → line-item details.

**MCTS-RAG** (arXiv:2503.20757, EMNLP 2025) applies Monte Carlo Tree Search to RAG, enabling **7B-scale models to match GPT-4o performance** on knowledge-intensive reasoning with 20%+ gains on ComplexWebQA.

**StructRAG** (arXiv:2410.08815, ICLR 2025) identifies the optimal data structure for each task (tables, graphs, timelines) and reconstructs documents accordingly before answering — particularly relevant for financial data that spans narrative and tabular formats.

### Agentic RAG is where financial document RAG gets powerful

Agentic RAG wraps retrieval in autonomous agent loops that plan, retrieve, evaluate, and iterate. The comprehensive survey **"Agentic Retrieval-Augmented Generation"** (arXiv:2501.09136, updated April 2026) catalogs four core patterns from Andrew Ng's framework: **Reflection** (self-evaluate retrieval quality), **Planning** (decompose complex queries into retrieval steps), **Tool Use** (calculators, SQL, APIs alongside vector search), and **Multi-Agent Collaboration** (specialized agents coordinate).

For financial documents, multi-agent architectures dominate. Pathway's LiveAI system for SEC filings uses specialized agent personas (Risk Management, Market Sentiment, Fundamental Analysis) plus a mathematical computation agent, achieving **56% accuracy on FinanceBench versus GPT-4 Turbo's 19% baseline**. The pattern assigns each document its own agent with a meta-agent coordinator on top.

The practical architecture for financial agentic RAG combines hybrid retrieval (BM25 weighted 0.6 + semantic search), data enrichment (metadata for document type, company, fiscal year, section), tool-use agents (calculator for numerical questions, SQL for structured data, vector search for narrative), and NL2SQL for querying structured financial data.

**Key frameworks**: LangGraph for agentic orchestration (graph-based state machines with native cycle support), LlamaIndex for RAG-first data workflows (100+ connectors, 35% retrieval accuracy boost in 2025), Haystack for regulated-sector pipelines (explicit DAG architecture, audit trails), and DSPy for programmatic optimization (raises RAG quality from 53% → 61% via MIPROv2 Bayesian optimization). A 2025 benchmark with identical components showed all frameworks achieved **100% accuracy** — differences lie in token efficiency, overhead, and developer experience.

---

## 2. Document parsing makes or breaks your financial RAG pipeline

Financial documents contain the hardest parsing challenges: merged-cell tables, multi-column layouts, charts, headers/footers, and 100+ page lengths. Your choice of parser directly determines retrieval quality.

### Tool comparison for financial documents

**Docling** (IBM, github.com/docling-project/docling, MIT license) leads for complex financial tables with **97.9% accuracy** on structured extraction benchmarks. It uses DocLayNet for layout analysis and TableFormer for table structure recognition, handles merged cells and multi-row headers natively, and supports XBRL financial report schemas — critical for SEC filings. The Granite-Docling-258M model (Apache 2.0, October 2025) performs end-to-end document conversion using a 258M-parameter VLM. It runs on commodity hardware with no GPU required for basic extraction, and integrates directly with LangChain, LlamaIndex, CrewAI, and Haystack.

**Reducto** ($108M total funding from a16z and Benchmark) targets enterprise-scale financial processing with a hybrid vision-first pipeline: layout-aware CV models → VLM interpretation → Agentic OCR with multi-pass correction. It excels on complex merged-cell tables, extracts underlying data from charts, and has processed **1 billion+ pages** for clients including top-5 hedge funds and Fortune 10 companies. It contributed RolmOCR (Apache 2.0, 8.29B params) to the open-source community. SOC 2 Type II certified with zero data retention options.

**LlamaParse** (by LlamaIndex) optimizes for speed at **~6 seconds constant processing time** regardless of document size, using specialist agents for tables and VLM integration for charts. SOC2/HIPAA/GDPR compliant. Enterprise users include KPMG, EY, and BP. It occasionally misses details in dense financial reports where Docling excels.

**PyMuPDF4LLM** (github.com/pymupdf/pymupdf4llm) requires zero GPU, handles native PDFs extremely fast, and supports auto-detection/removal of headers and footers. Best for quick prototyping on non-scanned digital PDFs before investing in heavier solutions.

**Azure Document Intelligence** offers pre-built models for 12+ financial document types (invoices, W-2s, 1099s, bank statements) at **$10 per 1,000 pages** with custom model training in 30 minutes. Significantly cheaper than Amazon Textract ($65/1,000 pages for tables) with richer semantic output.

**ColPali** (ICLR 2025) represents a paradigm shift: embed entire document pages as images using Vision Language Models, skipping OCR entirely. It outperforms all text-based pipelines on the ViDoRe benchmark, especially on tables and infographics. The traditional brittle pipeline (PDF → OCR → layout detection → table extraction → chunking → embedding) collapses to a simple PDF → page images → multi-vector embeddings → retrieval flow.

**Recommended parsing stack**: Docling for complex tables and XBRL filings (best accuracy), LlamaParse for speed-critical workflows, ColPali for visual documents with charts and complex layouts, and PyMuPDF4LLM for fast prototyping.

---

## 3. Chunking strategy determines what your retriever can find

The naive approach of fixed-size character splitting destroys table structure, breaks cross-references, and strips context from numbers. Financial documents demand smarter strategies.

### Contextual retrieval delivers the highest proven impact

Anthropic's **Contextual Retrieval** approach (September 2024) prepends LLM-generated context to each chunk before embedding. For every chunk, the LLM sees the entire document alongside the chunk and generates a situating statement: *"This chunk is from the Risk Factors section of Apple's 2024 10-K filing, discussing foreign currency exposure..."* Results: **35% reduction in retrieval failure** with contextual embeddings alone, **49%** with contextual BM25 added, and **67%** with re-ranking on top. Prompt caching makes this economically feasible — cache the full document, pay only incremental cost per chunk. This is the single highest-impact improvement you can make for financial document RAG.

**Late chunking** (Jina AI, arXiv:2409.04701) achieves similar results without LLM costs. The entire document passes through a long-context embedding model first, producing token-level embeddings that encode full document context, then chunk boundaries are applied after embedding. Each chunk retains contextual information — resolving references like "the company" → "Apple Inc." Benchmarks show **10–12% improvement** on documents with anaphoric references. Limited by model context length (8K tokens ≈ ~20 pages), so for 100+ page 10-Ks you'd apply it per section.

**Parent-child (small-to-big) retrieval** indexes small chunks (100–200 tokens) for precise matching but expands to larger parent chunks for the LLM at generation time. This is ideal for financial documents: retrieve the specific line mentioning "goodwill impairment" but pass the entire accounting note for full context. LlamaIndex's `AutoMergingRetriever` and LangChain's `ParentDocumentRetriever` implement this natively.

**Hierarchical chunking / RAPTOR** builds multi-level representations. HiChunk (arXiv:2509.11552, 2025) found evidence recall improves as hierarchical levels increase from 1→3 then plateaus. This maps directly to 10-K structure: filing → section → subsection → paragraph → table.

**Proposition-based chunking** (Chen et al., EMNLP 2024) decomposes text into atomic, self-contained factual statements. Recall@20 improved **+10.1%** with unsupervised retrievers. However, tables don't decompose naturally into propositions, limiting its applicability to financial narrative sections.

**Semantic chunking** splits by topic shifts rather than fixed size but has been challenged. A NAACL 2025 paper found fixed 200-word chunks matched or beat semantic chunking, and a February 2026 benchmark placed semantic chunking at **54% accuracy versus 69% for recursive 512-token chunks**. Test it against your baseline before committing.

**Financial-document-specific chunking** leverages regulatory structure: chunk by SEC section (Item 1, 1A, 7, 8), isolate each table as its own chunk with full headers and metadata, and use hybrid metadata enrichment (section type, company ticker, fiscal year, filing date). The best practice for 2026: parse with Docling → apply section-aware recursive chunking (256–512 tokens, 10–20% overlap) → enrich with contextual retrieval → hybrid search with reranking.

---

## 4. Embedding models and retrieval are where precision meets recall

### The right embedding model for financial documents

**Voyage-finance-2** is purpose-built for finance, outperforming OpenAI by **7%** and Cohere by **12%** on 11 financial retrieval datasets including SEC filings, financial news, and TAT-QA numerical reasoning. It offers 32K context and 1,024 dimensions. For managed API financial RAG, this is the default choice.

For self-hosted deployments, **Qwen3-Embedding-8B** (Apache 2.0) leads open-source models at **70.58 on MMTEB** with 32K context. **BGE-M3** (MIT license) uniquely produces dense, sparse, and multi-vector representations from a single model — enabling hybrid search without separate components.

**Matryoshka Representation Learning** is now industry standard across all major models, allowing you to truncate embeddings to smaller dimensions with graceful quality degradation — critical for cost optimization at scale.

The **Voyage 4 family** (2026) introduced industry-first asymmetric architecture: different models for queries versus documents sharing the same vector space, with MoE architecture cutting serving costs by **40%**. Voyage AI was acquired by MongoDB for $220M in February 2025.

### Hybrid search is non-negotiable for financial documents

Combining dense vector search with sparse keyword search (BM25 or SPLADE) captures both semantic meaning and lexical precision. Financial queries require this dual capability: "AAPL" must match exactly (not semantically approximate), "1099-MISC" and "Basel III" need keyword precision, while "Why are European operations underperforming?" needs semantic understanding.

**Reciprocal Rank Fusion (RRF)** merges ranked lists parameter-free: `RRF_score(d) = Σ 1/(k + rank_i(d))` with k=60 as standard. Benchmarks show hybrid achieves **NDCG ~0.85 versus dense-only ~0.72 versus sparse-only ~0.58** — an 18.5% MRR improvement over dense alone. Native hybrid support exists in Weaviate (alpha parameter), Qdrant, Milvus 2.6, Pinecone, and Elasticsearch.

### Re-ranking transforms good retrieval into great retrieval

Re-ranking after initial retrieval delivers **15–40% higher precision**. The current leaderboard: **Cohere Rerank v4.0 Pro** (ELO 1629) and **Zerank 2** (ELO 1638) lead proprietary options, while **MXBai V2** leads open-source. Cohere Rerank 3.5 specifically achieved SOTA on finance, e-commerce, and hospitality domains with 100+ language support.

**ColBERT's late interaction** (per-token MaxSim scoring) offers two orders of magnitude faster inference than cross-encoders while maintaining high accuracy. The **ModernBERT + ColBERTv2 pipeline** (arXiv:2510.04757, October 2025) achieves sub-100ms total latency with SOTA accuracy. **RAGatouille** (github.com/AnswerDotAI/RAGatouille) simplifies ColBERT integration.

The recommended retrieval pipeline: Dense (voyage-finance-2) + Sparse (BM25/SPLADE) → RRF fusion → ColBERT late interaction on top-100 → Cohere Rerank on top-10. Total cost per query: ~$0.015 for NDCG ~0.93.

### ColPali eliminates the parsing pipeline for visual documents

**ColPali** (ICLR 2025) embeds document pages directly as images via PaliGemma-3B, producing a 32×32 grid of 128-dim patch embeddings scored with ColBERT-style late interaction. It outperforms all text-based pipelines on ViDoRe, especially on tables and charts. For earnings presentations and annual reports heavy with visual elements, ColPali sidesteps OCR errors entirely. **ColQwen** (Apache 2.0 license) uses Qwen2-VL as the backbone.

---

## 5. Query understanding bridges the gap between user intent and retrieval

Financial queries are rarely simple lookups. "How did revenue growth compare to peers over the last three years?" requires decomposition, temporal routing, and multi-document retrieval.

**Query decomposition** breaks complex queries into atomic sub-queries. The example above becomes: (1) What was the company's revenue each year for 2022–2024? (2) Who are the peer companies? (3) What were peer revenues for the same period? Each sub-query retrieves independently, and results merge for final reasoning. LlamaIndex's `SubQuestionQueryEngine` and Haystack's Pydantic-schema decomposition implement this natively.

**HyDE (Hypothetical Document Embeddings)** generates hypothetical answers before retrieval, shifting from query-to-document matching to document-to-document matching. Benchmarks show **NDCG ~0.91 versus dense-only ~0.72**, but at +43–60% latency and ~$0.01 per query (100x basic hybrid). Use HyDE selectively for vague or exploratory queries; skip it for specific fact lookups. The inverse approach, **HyPE**, generates hypothetical queries per document at indexing time — up to **42% precision improvement** with no query-time cost.

**Query routing** directs queries to appropriate retrievers based on intent. For financial RAG: "What was Q3 revenue?" routes to SQL over structured data; "Why are European operations underperforming?" routes to both SQL and vector search; "What does regulation XYZ mean?" routes to the document vector store. Agentic routing achieves **78% accuracy on complex multi-hop queries versus 34% for traditional RAG**.

**Step-back prompting** abstracts specific queries into broader ones: "What was Apple's Q3 2024 EBITDA margin?" becomes "What were Apple's financial performance metrics in 2024?" This retrieves broader context before narrowing to the specific answer.

---

## 6. Financial documents present eight unique RAG challenges

**Numerical precision** is the most critical challenge. Standard embeddings treat numbers as tokens without mathematical meaning. The solution: extract key numerical values as structured metadata, use tool-calling for arithmetic (never ask the LLM to compute "revenue growth YoY" — retrieve raw numbers and call a calculator), and implement dual-index approaches combining dense vectors with structured metadata. Benchmarks like FinQA, TAT-QA, and DocFinQA specifically target this.

**Tables with merged cells** require specialized handling. Hierarchical JSON serialization outperforms flat formats; markdown is a practical middle ground. The critical rule: **never split a financial table across chunks**. Each table should be a single chunk with full headers, accompanying footnotes, and metadata (table title, page number, section context). TableRAG processes linearized markdown tables with iterative reasoning loops for complex structures.

**Cross-references** ("See Note 15 to the Financial Statements") break under standard chunking. Graph-grounded approaches like FinSage's multi-path retrieval resolve these by maintaining edges between sections. A proposed architecture using Docling-graph transforms SEC filings into metadata-enriched graphs with macro-routing (document types/timeframes), meso-routing (sections), and micro-routing (granular data points).

**Temporal comparisons** across filing years cause a **14.35% accuracy drop** compared to single-document queries (Fin-RATE benchmark, 2025). The solution: tag every chunk with fiscal year and quarter metadata, normalize temporal expressions (FY2018, FY18 → "fiscal year 2018"), and use entity-aware routing that raises year coverage from 94.6% to **98.7%**. **TMMHybridRAG** (2025) integrates temporal information into every entity and relation as properties.

**Regulatory jargon** demands domain-specific embeddings. FinBERT achieves **88% semantic accuracy versus 62% for generic models** on financial text. voyage-finance-2 outperforms general-purpose embeddings by 7–12% on financial retrieval. **FinMTEB** (2025) provides a domain-specific evaluation benchmark.

**Long documents** (100+ page 10-Ks) benefit from RAPTOR's hierarchical summarization, structure-aware chunking on logical boundaries (section headers, table boundaries), and extended context windows. For some use cases, chunk sizes matching the LLM's max context (128K+ tokens) can work, but this trades cost for completeness.

**Multi-document reasoning** — comparing across multiple filings — shows an **18.60% accuracy degradation** and a 75.44% "Missing Evidence" rate for cross-entity comparisons. Metadata-driven retrieval (pre-filtering by company, filing type, year) combined with document-level routing addresses this. Mafin 2.5's PageIndex framework preserves hierarchical document structure and achieved **98.7% accuracy on FinanceBench**.

**Accuracy verification** requires citation-based grounding with page numbers and section headers, cross-encoder re-ranking fine-tuned on financial data, and ensemble/voting methods across multiple extraction approaches.

---

## 7. Evaluation is your most important investment

Without systematic evaluation, you're flying blind. Set up evaluation on day one — teams that do iterate **3–5x faster**.

**RAGAS** (Apache 2.0, ~25K GitHub stars) is the de facto standard. Core metrics: Context Precision (is retrieved context relevant?), Context Recall (did we find all relevant context?), Faithfulness (is the answer grounded in context?), Answer Relevancy (does it address the question?). Its Knowledge Graph-based test generation creates diverse question types from your documents. The v2 update (April 2025) added custom metric builders and CLI quickstart.

**DeepEval** (by Confident AI) adds CI/CD integration via pytest — block deployments when quality regresses. Its DAG metric builder enables custom evaluation logic, and it generates reasoning explanations alongside scores (not just numbers). The "RAG Triad" (Answer Relevancy, Faithfulness, Contextual Relevancy) provides a clean reference-free evaluation.

**Arize Phoenix** combines observability with evaluation via OpenTelemetry tracing, embedding visualization for cluster analysis, and human annotation queues. It's framework-agnostic and self-hostable.

For financial RAG, target these production thresholds:

- **Faithfulness**: >95% (financial accuracy is non-negotiable)
- **Context precision**: >85%  
- **Context recall @20**: ≥0.80
- **Factual correctness**: >95% for numbers and dates
- **Numerical accuracy**: zero tolerance for errors in financial figures
- **p95 latency**: <2 seconds end-to-end

**Existing financial benchmarks** include FinanceBench (gold-standard SEC filing QA), FinQA/ConvFinQA (numerical reasoning), TAT-QA (tabular + textual QA), Fin-RATE (multi-level evaluation across detail, comparison, and longitudinal tracking), and FinTMMBench (5,676 temporal-aware multi-modal questions).

For synthetic test generation, use RAGAS's Knowledge Graph approach with custom splitters for financial sections, or DeepEval's RAG Synthesizer. Always use a different LLM for dataset creation than for RAG generation to avoid self-enhancement bias. The systematic improvement loop: baseline metrics → change one variable (embedding model, chunk size, prompt, re-ranker) → evaluate on the same dataset → compare → deploy if improved → monitor in production.

---

## 8. The recommended 2026 production stack

### Vector databases by use case

**Qdrant** for filter-heavy financial workloads (metadata filtering by company, year, section), with a generous free tier and strong community. **Weaviate** for best-in-class native hybrid search. **Pinecone** for zero-ops managed deployments with 7ms p99 latency. **pgvector/pgvectorscale** if you're already on PostgreSQL — recent benchmarks show **471 QPS at 99% recall on 50M vectors**, 11.4x better than Qdrant in specific configurations. **Milvus** for billion-vector scale. Start with Chroma for prototyping, graduate to Qdrant or Weaviate for production.

### Orchestration framework strategy

Use **LlamaIndex for retrieval** (best RAG ergonomics, ~6ms overhead, 100+ data connectors) combined with **LangGraph for agentic orchestration** (graph-based state machines with native loops and self-correction). This hybrid is recommended by multiple production teams. Add **DSPy** when you need systematic prompt optimization — its MIPROv2 optimizer jointly tunes instructions and few-shot demos for ~$1.50 per run. Use **Haystack** in regulated environments requiring explicit, auditable pipeline DAGs.

### LLM selection

**Claude Sonnet 4.5** for production financial RAG: 1M token context at flat pricing (no surcharge), strong reasoning, safety focus. **GPT-4.1 mini** as a cost-effective alternative with structured output support. **Llama 4 Scout** (10M token context, open weights) for on-premise deployment when financial data cannot leave your infrastructure. Use a **multi-provider routing strategy** in production: cheap models for simple queries, powerful models for complex reasoning — this reduces costs by **40–60%**.

### Open-source RAG applications worth evaluating

**RAGFlow** (github.com/infiniflow/ragflow, 30K+ stars) offers deep document understanding with template-based chunking and GraphRAG support. **Kotaemon** (20K+ stars) provides a clean RAG UI with hybrid pipeline and GraphRAG via NanoGraphRAG/LightRAG. **Cognita** (TrueFoundry) bridges Jupyter prototyping to production with 7 customizable components.

---

## 9. A 12-week roadmap from zero RAG to production financial document system

### Weeks 1–2: Build naive RAG and establish evaluation

Start with LlamaIndex + Chroma + OpenAI text-embedding-3-large + GPT-4.1-mini. Download Apple or Tesla's 10-K from SEC EDGAR. Parse with PyMuPDF4LLM, chunk with `RecursiveCharacterTextSplitter` (1,000 tokens, 200 overlap), embed, store, and query. Ask: "What was total revenue?" and "What are the key risk factors?" In week 2, create 20 manual question-answer pairs and run RAGAS evaluation to establish baseline scores. Experiment with chunk sizes (500, 1,000, 1,500). **Do not skip evaluation setup — it's the foundation for everything.**

Key resources: "Learn RAG From Scratch" (freeCodeCamp/LangChain, YouTube), Anthropic's contextual retrieval blog, DSPy RAG tutorial (dspy.ai/tutorials/rag/).

### Weeks 3–4: Add hybrid search, re-ranking, and multi-document support

Upgrade to Qdrant Cloud (free tier) with hybrid search (BM25 + dense, RRF fusion). Add Cohere Rerank. Extract tables using Docling or Azure Document Intelligence. Add metadata filters (section_type, fiscal_year, company). Re-evaluate with RAGAS — target **15%+ improvement**. In week 4, index three years of 10-K filings, implement query decomposition via LlamaIndex's SubQuestionQueryEngine, add contextual chunking (Anthropic approach), and build multi-filing comparison capabilities.

### Weeks 5–8: Agentic RAG and Graph RAG

Build a LangGraph-based financial research agent with tools: SEC filing search, financial calculator, vector retrieval. Implement adaptive routing (simple queries → direct retrieval; complex → multi-step), corrective RAG (grade documents, fallback to web search), and self-reflection. Optimize with DSPy MIPROv2 on 50 training questions. In weeks 7–8, build a knowledge graph from 10-K filings using Microsoft GraphRAG or LightRAG, test multi-hop queries ("Which companies share board members and compete in the same market?"), and implement semantic caching.

### Weeks 9–12: Production hardening and monitoring

Select production vector DB (Qdrant Cloud or Weaviate), containerize with Docker/Kubernetes, implement multi-tenant isolation, authentication (JWT/OAuth), RBAC, PII detection, and audit logging for compliance. Set up Langfuse or Arize Phoenix for tracing every RAG call. Monitor p95 latency, faithfulness, retrieval recall, hallucination rate, and cost per query. Implement user feedback (thumbs up/down), weekly RAGAS batch evaluation, drift detection, and A/B testing for RAG improvements. Budget **20–30% extra infrastructure cost** for governance and compliance modules — non-negotiable in regulated financial environments.

---

## Conclusion: build iteratively and let evaluation guide you

The most important insight across all the research: **evaluation-driven iteration beats architectural complexity**. Teams that set up RAGAS from day one and methodically test one variable at a time (embedding model → chunk size → re-ranker → prompt template) consistently outperform teams that build elaborate architectures without measurement. Start with the simplest viable pipeline (recursive chunking + hybrid search + re-ranking), measure ruthlessly, and add complexity only where evaluation shows gaps. For financial documents specifically, the three highest-impact investments are contextual retrieval (67% error reduction), domain-specific embeddings like voyage-finance-2 (7–12% retrieval improvement), and hybrid search with re-ranking (NDCG 0.58 → 0.93). ColPali represents a genuine paradigm shift for visual financial documents that you should evaluate early. The field is moving fast — GraphRAG, agentic patterns, and vision-language retrieval were research novelties in 2024 and are production-ready in 2026.

# FAQ Summary

1. **Public data first, then your documents** — Start with a public dataset (SEC EDGAR + FinanceBench) for 1 week to calibrate your pipeline against known ground truth, then switch to your own documents in week 2 to tackle real parsing challenges. Don't linger on public data.

2. **Pairing public data for evaluation** — Download 3–5 SEC 10-K filings, grab FinanceBench (~150 QA pairs with verified answers), filter questions to your filings, then run your pipeline and compare against gold answers using RAGAS scores.

3. **Pipeline progression (7 levels)** — Start with a naive baseline (PyMuPDF4LLM + recursive chunking + Chroma), then iteratively improve: fix parsing (Docling) → hybrid search + reranking (Qdrant + Cohere) → contextual chunking + domain embeddings (voyage-finance-2) → query decomposition → agentic RAG (LangGraph) → Graph RAG. **Change one thing, re-eval, compare** at every level.

4. **One company, one filing first** — Don't use multiple datasets early. Start with Apple's 10-K, debug core pipeline, then expand: 3 companies (cross-company retrieval) → 3 years same company (temporal reasoning) → your own documents.

5. **FinanceBench is your test suite, not your index** — Index the actual SEC filing PDFs into your vector DB. Keep FinanceBench as the external answer key for evaluation. Never index FinanceBench itself.

---

# FAQ
1. should I start with public dataser or our document
Great question. Given you're a senior engineer new to RAG, here's the direct answer:

**Start with a public dataset first, then switch to your documents within 1–2 weeks.**

The reasoning is practical. Public financial datasets give you a known ground truth to validate your pipeline against before you introduce the unknowns of your own corpus. Specifically:

**Week 1: Public data** — use SEC EDGAR filings (Apple, Tesla, or Microsoft 10-Ks are the go-to). Pair with **FinanceBench** (gold-standard QA pairs on SEC filings) so you have pre-built evaluation questions with verified answers. This lets you isolate pipeline issues (bad chunking, weak retrieval) from data issues (messy internal PDFs, weird formatting).

**Week 2: Your documents** — once your baseline RAGAS scores look reasonable on public data, swap in your actual company reports. This is when you'll discover the real problems: your documents likely have unique table formats, watermarks, headers/footers, or layout quirks that public 10-Ks don't. Better to hit those with a pipeline you already trust.

The trap to avoid: spending weeks perfecting a pipeline on clean SEC filings, then discovering your internal documents have completely different parsing challenges. So don't linger on public data — it's a calibration step, not the goal.

If your company's reports are already SEC filings (10-Ks, 10-Qs), you could arguably start directly with those since FinanceBench covers the same format. But if they're internal reports with non-standard layouts, the two-phase approach saves you debugging time.

2. how pair two public data as you said

Here's the concrete setup:

**Step 1: Download SEC filings**

Go to [SEC EDGAR Full-Text Search](https://efts.sec.gov/LATEST/search-index?q=%22annual+report%22&dateRange=custom&startdt=2023-01-01&enddt=2024-12-31&forms=10-K) and grab 3–5 10-K filings (Apple, Microsoft, Tesla are well-studied). Download the HTML or PDF versions.

**Step 2: Get FinanceBench**

FinanceBench is on GitHub: `github.com/patronus-ai/financebench`. It contains ~150 question-answer pairs grounded in real SEC filings with verified answers, page references, and evidence text. Each entry looks like:

- **Question**: "What was Apple's total revenue in FY2023?"
- **Gold answer**: "$383.3 billion"
- **Evidence**: exact excerpt + page number
- **Filing**: Apple 10-K FY2023

**Step 3: Match them**

Filter FinanceBench questions to the filings you downloaded. If you grabbed Apple's 10-K, pull all Apple questions from the dataset. This gives you maybe 10–20 QA pairs per company — enough for a meaningful baseline.

**Step 4: Run your pipeline and evaluate**

```
Your RAG pipeline answer → compare against gold answer
                         → RAGAS scores (faithfulness, context recall)
                         → manual inspection of failures
```

The key workflow: ask your RAG system each FinanceBench question, collect the generated answer + retrieved chunks, then run RAGAS with the gold answers as reference. This tells you exactly where retrieval fails (wrong chunks) versus where generation fails (right chunks, wrong answer).

**Alternative if FinanceBench coverage is thin for your filings**: create 20 QA pairs manually by reading the filing and writing questions yourself. Mix simple lookups ("What was net income?"), table reasoning ("How did gross margin change YoY?"), and cross-section questions ("What risk factors relate to the revenue decline mentioned in MD&A?"). This takes about 2 hours but gives you a perfectly matched eval set.

3. ok, what is pipeline to start and improve


Here's the progression from simplest to SOTA, each step building on the last. Only move to the next level when evaluation shows you need it.

---

**Level 1 — Naive baseline (Day 1–3)**

```
PDF → PyMuPDF4LLM → Recursive chunking (512 tokens, 100 overlap)
    → OpenAI text-embedding-3-small → Chroma → GPT-4.1-mini → Answer
```

Eval: Run FinanceBench, record RAGAS scores. This will be bad — that's the point. You now have a number to beat.

---

**Level 2 — Fix parsing (Day 4–7)**

Replace PyMuPDF4LLM with **Docling** for table-heavy filings. Parse tables as markdown with full headers preserved. Keep each table as a single chunk (never split). Add metadata to every chunk: `section_type`, `page_number`, `fiscal_year`.

Re-eval. If table questions improved but narrative questions didn't, parsing was your bottleneck.

---

**Level 3 — Hybrid search + re-ranking (Week 2)**

```
Query → BM25 + Dense search (parallel) → RRF fusion (top-100)
      → Cohere Rerank v3.5 (top-5) → LLM → Answer
```

Switch from Chroma to **Qdrant** (supports hybrid natively). This is the single biggest retrieval improvement — expect NDCG to jump from ~0.58 to ~0.85+.

Re-eval. Compare against Level 2.

---

**Level 4 — Contextual chunking + domain embeddings (Week 3)**

Apply **Anthropic's contextual retrieval**: for each chunk, prepend an LLM-generated context summary ("This chunk is from Item 7 of Apple's FY2024 10-K, discussing operating expenses..."). Switch embedding model to **voyage-finance-2**.

Re-eval. Expect another 15–30% error reduction.

---

**Level 5 — Query understanding (Week 4)**

Add **query decomposition** for complex questions. "How did gross margin compare to peers over 3 years?" becomes 3 sub-queries, each retrieving independently, results merged before generation.

Add **metadata pre-filtering**: if the query mentions "FY2023", filter to only FY2023 chunks before vector search.

Re-eval on multi-step FinQA/TAT-QA questions specifically.

---

**Level 6 — Agentic RAG (Weeks 5–8)**

```
Query → Router Agent
         ├── Simple lookup → Direct retrieval
         ├── Numerical → Retrieve + Calculator tool
         ├── Comparison → Query decomposition + multi-doc retrieval
         └── Unclear → HyDE → Retrieval
       → Evaluator Agent (grade retrieved docs)
         ├── Good → Generate answer
         └── Bad → Retry with reformulated query
       → Answer + Citations
```

Build with **LangGraph**. Add self-correction: if the evaluator scores retrieved context low, the agent reformulates and retries (max 2 loops).

Re-eval. This is where complex financial reasoning questions start working.

---

**Level 7 — Graph RAG + full production (Weeks 9–12)**

Add **LightRAG or GraphRAG** for cross-reference resolution and multi-document reasoning. Implement semantic caching, monitoring (Langfuse/Phoenix), and the full production stack from the guide.

---

**The key rule at every level**: change one thing, re-eval, compare. If the score didn't improve, revert and try something else. Never stack multiple changes without measuring in between.

4. should I develop with multiple public dataset
No. Start with **one company, one filing**.

Apple's 10-K is the best choice — it's the most covered in FinanceBench, well-structured, and has complex enough tables to surface real problems.

**The reasoning**: multiple datasets add noise when you're debugging. If your pipeline fails on a question, you need to know whether it's a parsing issue, a chunking issue, a retrieval issue, or a generation issue. With one filing, you can literally open the PDF side-by-side and trace every failure. With five filings, you're guessing.

**When to add more filings**:

After your pipeline scores well on single-document Apple questions (faithfulness >90%, context recall >80%), **then** add 2 more companies. This tests multi-document retrieval — "Compare Apple's margin to Microsoft's" — which is a different failure mode.

After that works, add **multiple years** of the same company. This tests temporal reasoning — "How did revenue trend from FY2022 to FY2024?" — another distinct failure mode.

So the progression is:

1. **1 company, 1 year** — debug your core pipeline
2. **3 companies, 1 year each** — debug cross-company retrieval
3. **1 company, 3 years** — debug temporal reasoning
4. **Your own documents** — debug domain-specific parsing

Each stage surfaces a specific class of problems. Jumping straight to a large diverse dataset just means you're fighting every problem at once with no way to isolate the cause.

5. hmm so how we index all company in financebench
You don't — and that's the key insight.

**FinanceBench is your test suite, not your index.** You index the PDFs, not FinanceBench.

Here's how it works:

**What goes into your vector database**: the actual SEC filing PDFs (parsed, chunked, embedded). Start with just Apple's 10-K.

**What stays outside as your answer key**: the FinanceBench JSON file. You only use it to check your pipeline's output.

The workflow:

```
1. Download Apple 10-K PDF from SEC EDGAR
2. Parse → Chunk → Embed → Store in Qdrant
3. Open FinanceBench JSON
4. Filter to Apple questions only (~15-20 questions)
5. For each question:
     → Send to your RAG pipeline → Get answer
     → Compare against FinanceBench gold answer
     → Score with RAGAS
6. Review failures, improve pipeline, repeat
```

When you're ready for multi-company (Level 2), you download Microsoft and Tesla 10-Ks separately, add them to your index with company metadata, then filter FinanceBench to those companies too.

**You never index FinanceBench itself.** It's purely evaluation data — like how you never put your unit test assertions into your application database.

Does that clear it up?