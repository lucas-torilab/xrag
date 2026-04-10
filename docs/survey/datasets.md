# Datasets

- **FinanceBench** 
- **T2-RAGBench**
- FinDER
Here's the landscape of RAG evaluation datasets, organized from most to least relevant for your financial report use case:

## Tier 1 — Financial domain, directly relevant

**FinanceBench** (Patronus AI, 2023) is the gold standard for financial RAG. It contains 10,231 questions about publicly traded companies with corresponding answers and evidence strings, drawn from real SEC filings. The open-source sample includes 150 annotated question-answer-evidence triplets. Each entry has a question, gold answer, justification, question type, reasoning type, and evidence with page-level provenance. It tests extraction, numerical reasoning, and domain knowledge. Limitation: only 150 public questions, single-document focus, no multi-hop.

**FinQA** (Chen et al., EMNLP 2021) focuses specifically on numerical reasoning over financial tables. It requires numerical reasoning over multiple unstructured and tabular inputs to arrive at the answer, totalling 8,281 financial QA pairs sourced from 500 annual reports of S&P 500 companies on annualreports.com. Answers are formulas or computed values. Closest to your calculation-type questions but doesn't test retrieval — context is pre-given.

**TAT-QA** (Zhu et al., 2021) tests hybrid text-and-table reasoning. It evaluates the essential ability to synthesize information from both text and tables. Contains ~16K QA pairs from financial reports. Similar scope to FinQA but explicitly mixes text paragraphs with adjacent tables.

**FinTextQA** (Chen et al., ACL 2024) is for long-form financial QA. It comprises 1,262 high-quality, source-attributed QA pairs extracted from finance textbooks and government agency websites, with a RAG-based LFQA system including embedder, retriever, reranker, and generator. Tests explanation-type questions rather than extraction.

**DocFinQA** (Reddy et al., 2024) extends FinQA to full-length SEC documents. DocFinQA limits retrieval to a single pre-selected relevant document, but the documents are 100K+ tokens, making retrieval within a single long filing the core challenge. Closest to your real-world setting of querying one annual report.

**FinDER** (Choi et al., 2025) is the newest and most RAG-focused. FINDER is explicitly designed to test RAG systems with ambiguous, expert-level queries that mimic real-world financial analysis. Contains 5,703 query-evidence-answer triplets with realistic analyst-style questions including domain jargon and abbreviations. Tests retrieval quality heavily.

**FinRAGBench-V** (Zhao et al., 2025) adds the multimodal dimension. It includes a bilingual retrieval corpus with 60,780 Chinese and 51,219 English pages, along with a human-annotated QA dataset spanning heterogeneous data types and seven question categories, with visual citation for traceability.

**T2-RAGBench** (2025) is purpose-built for text+table RAG. It was constructed by restructuring FinQA, ConvFinQA, and TAT-DQA into context-independent questions, adding company metadata, and reformulating all questions using Llama 3.3-70B to ensure they have exactly one correct answer without access to the original context. Totals ~30K QA pairs.

**FinS-Pilot** (CIKM 2025) focuses on real-time financial RAG. Existing financial benchmarks like FinanceBench and FinQA focus narrowly on static financial statement analysis without evaluation of real-time queries, while FiQA incorporates temporal aspects but with synthetic queries that fail to capture authentic user intent.

## Tier 2 — General domain, widely used for RAG

**CRAG** (Meta, 2024) is the comprehensive general RAG benchmark. Contains 4,409 QA pairs across 8 domains with web and knowledge graph retrieval. Tests simple, conditional, comparative, aggregation, and set questions. Not financial-specific but the question taxonomy is excellent.

**RAGBench** (Galileo, 2024) aggregates 12 existing datasets into 100K examples with standardized TRACe annotations. It includes FinQA and TAT-QA as component datasets alongside CovidQA, HotpotQA, MS Marco, CUAD (legal), and others, with span-level relevance, utilization, and adherence labels.

**GaRAGe** (Amazon, ACL 2025) provides 2,366 examples with fine-grained grounding annotations linking each answer claim to specific retrieved snippets. Best dataset for testing grounding verification.

**RAGEval** (ACL 2025) uses a schema-based approach to generate scenario-specific evaluation data. It proposes three novel metrics — Completeness, Hallucination, and Irrelevance — and shows high consistency with human evaluations.

**MultiHop-RAG** (Tang & Yang, 2024) specifically tests multi-hop reasoning across multiple documents. Good for testing your cross-reference questions.

## Tier 3 — Older or narrower scope

**FiQA** (2018) — opinion-based financial QA, mainly sentiment. **ConvFinQA** (2022) — conversational multi-turn financial QA. **HotpotQA** — general multi-hop, not financial. **NaturalQuestions** — general single-hop from Google search.

## What to use for your Neksai project

Start with **FinanceBench** as your primary reference for format and question style — its evidence provenance schema (evidence_text + page + document) directly inspired your golden dataset design. Use **T2-RAGBench** or **FinQA** as a secondary reference for table-heavy numerical reasoning evaluation. For multi-hop testing, look at **FinDER** for realistic analyst-style queries. Your custom dataset fills the gap that none of these cover: single-company, full-report RAG with deterministic + LLM-judge hybrid evaluation and mandatory telemetry scoring.
