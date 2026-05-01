# Chunking — Methods, EDA, and Evaluation Survey

A survey of (a) chunking methods worth knowing about, (b) EDA dimensions
to inspect on a chunk set before running expensive evals, and (c)
evaluation methodologies that compare chunkers. Written to inform the
next chunker iteration in this repo.

Last refreshed: 2026-04-25.

---

## 1. Scope and framing

"Chunking" sits between parsing (raw → normalized elements) and
indexing (chunks → vectors). A chunker decides:

1. **Boundaries** — where to cut.
2. **Granularity** — how large each unit is.
3. **Context carried** — what surrounding signal (heading path, sibling
   text, table neighbors) travels with the chunk.
4. **Hierarchy** — whether the output is a flat list or a parent/child
   tree retrievable at multiple resolutions.

A "good" chunker is judged not in isolation but against a downstream
RAG pipeline: retrieval recall/precision, end-to-end faithfulness and
answer relevance, and cost (chunk count, embedding tokens, prompt
tokens). The literature pulls in two directions:

- **For long, well-structured single documents** ("in-document"
  retrieval), discourse-aware/LLM-guided chunkers win
  ([Beyond Chunk-Then-Embed taxonomy paper][taxonomy], [LumberChunker][lumber-paper]).
- **For corpus-wide retrieval** ("in-corpus"), simple structural
  chunkers (paragraph / fixed-size with the right size) match or beat
  LLM-guided ones at a fraction of the cost
  ([taxonomy paper][taxonomy], [Chroma research][chroma]).

That tension — different best-chunker for in-doc vs in-corpus — is the
single most actionable finding to internalize before reading anything
else here.

---

## 2. Chunker landscape (taxonomy)

The cleanest 2D taxonomy ([Beyond Chunk-Then-Embed][taxonomy]):

|                                | **Pre-embedding** (chunk → embed) | **Contextualized** (embed → chunk) |
|--------------------------------|-----------------------------------|------------------------------------|
| **Structure-based**            | fixed-size, recursive, paragraph, sentence, layout-aware | late chunking with paragraph/sentence boundaries |
| **Semantic / LLM-guided**      | semantic-similarity, proposition-based, LumberChunker, agentic | late chunking with semantic boundaries |

### 2.1 Structure-based, pre-embedding (the workhorses)

- **Fixed-size / token splitter** — uniform N-token chunks. Strong
  baseline; surprisingly hard to beat in corpus retrieval at well-tuned
  N=200–400 ([Chroma][chroma]).
- **RecursiveCharacterTextSplitter** (LangChain) — splits on a priority
  list of separators (`\n\n`, `\n`, ` `, char). Chroma's evaluation
  found RecursiveCharacter at 200 tokens, no overlap, was the strongest
  off-the-shelf method at recall 88.1%, IoU 6.9% ([Chroma][chroma]).
- **Paragraph / sentence chunking** — preserves natural boundaries.
  In a recent 36-method benchmark, **Paragraph Group Chunking achieved
  the highest mean nDCG@5 ≈ 59%** across six domains
  ([Systematic Investigation][systematic]).
- **Layout-aware chunking** — uses parser output (Title, Header, Table,
  List, Figure) to keep semantic units intact. Critical for tables
  (preserve header rows), lists (don't split mid-list), and headings
  (carry the path) ([Google Document AI layout parser][gdai-layout],
  [Vision-Guided Chunking][vision-chunk]).
- **Hierarchical / parent-child** — index small leaves for retrieval,
  return larger parents for context. Parents are typically 500–2000
  tokens, children 100–500 tokens. Removing the hierarchical
  structuring step in [HiDoc][hidoc] caused ~20% degradation in
  long-context QA.

### 2.2 Semantic / embedding-driven

- **Semantic chunking** — embed sentences, cut where consecutive cosine
  distance exceeds a threshold. Threshold is typically a percentile of
  the distance distribution; **start at p95 and step down** if chunks
  end up too large ([Superlinked semantic chunking][superlinked]).
  LangChain/LlamaIndex implementations expose `breakpoint_threshold_type`
  ∈ {percentile, standard_deviation, interquartile} ([LlamaIndex semantic][llama-semantic]).
- **ClusterSemanticChunker** (Chroma) — formulates chunking as a DP
  over sentence embeddings: maximize within-chunk cosine similarity
  subject to a max length. Achieves recall 87.3%, IoU 8.0% at 200
  tokens, the highest IoU in Chroma's eval ([Chroma][chroma]).
- **Proposition-based** — LLM decomposes prose into atomic facts,
  each becomes a chunk. Strong for fact retrieval; expensive.

### 2.3 LLM-guided / agentic

- **LumberChunker** ([Duarte et al., EMNLP 2024 Findings][lumber-paper]) —
  iteratively prompts an LLM (Gemini 1.5 Pro in the paper) to mark
  topic-shift points within sliding windows of paragraphs. **+7.37%
  DCG@20 over recursive on GutenQA** (3,000 QA pairs over 100 Project
  Gutenberg books); also competitive vs. naively feeding all 1.5M
  tokens to the long-context model. Best on long, well-structured
  single documents.
- **LLMSemanticChunker** (Chroma) — GPT-4o tags boundaries directly.
  In Chroma's eval, recall 91.9% but precision/IoU only 3.9%; size is
  uncontrolled (~240 tokens average) so chunks are larger and noisier.
- **Agentic / topology-aware** (e.g. [TopoChunker][topo]) — multi-pass
  planning over the document; effective on heterogeneous corpora,
  expensive to run.

### 2.4 Late chunking (contextualized)

[Late Chunking][late-chunking] (Jina, [arXiv 2409.04701][late-arxiv]):
embed the entire document with a long-context encoder, then mean-pool
token embeddings within chunk spans. The chunk embedding is conditioned
on the whole document, so anaphora ("the company", "this quarter")
remain resolvable.

- Headline (BEIR, jina-embeddings-v2): SciFact nDCG@10 66.10 vs 64.20,
  TRECCOVID 64.70 vs 63.36, NFCorpus 29.98 vs 23.46.
- Average improvement ~3.6% relative across three models and four
  datasets; bigger gains on longer docs.
- Costs nothing in training but caps each document at the encoder's
  context window (8k for jina-v2/v3).

### 2.5 Augmentation, not strictly chunking

- **Contextual Retrieval** ([Anthropic][anthropic-cr]) — for each chunk,
  ask an LLM to write a short doc-aware preamble; prepend before
  embedding **and** indexing into BM25. Reduces top-20 retrieval
  failure rate by 35% (embeddings only), 49% (with contextual BM25),
  67% (with reranker). Caching makes the per-chunk cost ~$1.02/M
  tokens. Doesn't change boundaries — changes what each chunk
  *contains*.
- **ChunkRAG** ([arXiv 2410.19572][chunkrag]) — semantic chunking +
  LLM relevance scoring per chunk to filter retrieved set before
  generation. Improves accuracy at the cost of an LLM call per chunk
  per query.
- **Mix-of-Granularity (MoG)** ([arXiv 2406.00456][mog]) — train a
  router that picks granularity per query; MoG-Graph extends to
  multi-hop by treating chunks as a graph.

---

## 3. EDA: what to measure on a chunk set

Run these *before* paying for an eval. Cheap descriptive statistics
catch most failure modes that would otherwise show up as low recall.

### 3.1 Length distribution

- **Token count distribution** per chunk: mean, p50, p90, p95, max,
  min. Use the same tokenizer the embedding model uses (BPE-aware,
  not whitespace).
- **Character count** as a sanity backup (tokenizer-free).
- **Outliers**: chunks > embedding model's max sequence length get
  silently truncated. Anything > 8k for `text-embedding-3-large` is
  a bug.
- **Tail check**: long tail of huge chunks usually means the chunker
  failed to find a boundary inside a section (e.g. an unbroken table
  body, a long list).

A common starting point cited across vendor docs is ~250 tokens (~1k
chars), then sweep ([machinelearningplus chunk size guide][mlplus]).
For long-document QA, [Rethinking Chunk Size][rethinking] shows
optimal chunk size is dataset- and model-dependent — fact-dense (SQuAD)
favors 64–128 tokens, dispersed-answer corpora (NarrativeQA, TechQA)
need 512–1024.

### 3.2 Type / structural mix

- **Chunk type counts**: text, table, image/figure, list, heading-only.
- **Heading coverage**: % of chunks that carry a non-empty
  `heading_path`. Flat results suggest the parser collapsed depth and
  a multi-level chunker (e.g. `title_hierarchy`) is needed.
- **Heading depth distribution**: histogram of `len(heading_path)`.
- **Table chunks**: fraction of total, average context attached
  (`pre_text` / `post_text` length), HTML→Markdown coverage.
- **Orphan content**: any source elements not represented in any
  chunk. Easy to compute as `set(element_ids) − ∪ chunk.source_element_ids`.

### 3.3 Boundary quality

- **Boundary alignment rate**: fraction of boundaries that fall on
  a heading, paragraph break, or sentence end (vs. mid-sentence).
- **Section completeness**: how often is a logical section split
  across multiple chunks? (Use heading path as the section key.)
- **Cross-chunk dependency**: count anaphora ("it", "this", "above")
  in chunk-initial positions — high counts predict retrieval failure
  unless contextual retrieval or late chunking is used.

### 3.4 Semantic cohesion (intrinsic, embedding-based)

- **Intra-chunk cosine variance**: embed each sentence in a chunk;
  compute mean pairwise cosine distance. Low variance ⇒ topically
  coherent chunk. ClusterSemanticChunker explicitly minimizes this.
- **Inter-chunk separation**: cosine between adjacent chunk embeddings.
  Very high values (>0.95) indicate over-chunking (chunks redundant
  with neighbors).
- **2D projection**: UMAP/PCA over chunk embeddings, colored by
  document or chunk type. Clusters reveal duplicates, near-duplicates,
  and the type-mix structure of the corpus
  ([RAGxplorer][ragxplorer]).

### 3.5 Family / hierarchy stats

- **Parent → child fan-out**: distribution of `len(child_chunk_ids)`.
  Singleton parents and 100-child parents both deserve a look.
- **Family token mass**: total tokens per parent (parent body + all
  children). Big families dominate the recall budget at retrieval
  time.
- **Duplicate / overlap rate**: ratio of distinct content to total
  content. Parent/child schemes often double-index by design — track
  it explicitly.

### 3.6 Coverage of the source

- Token-level coverage: `Σ chunk_tokens / source_tokens`. <1.0 means
  content was dropped (e.g. images, footnotes); >1.0 means
  redundancy (parent/child or sliding-window overlap).
- Per-document chunk count distribution: outliers (1 chunk for a 50-page
  doc, or 800 chunks for a 5-page doc) usually indicate a parser/chunker
  bug, not interesting structure.

### 3.7 Tools

- **Hugging Face Chunk Visualizer** ([m-ric/chunk_visualizer][hf-chunk-viz])
  — quick boundary preview.
- **RAGxplorer** ([repo][ragxplorer-repo]) — 2D embedding map of
  chunks vs queries; great for spotting clusters and orphans.
- This repo's `chunk review` HTML browser already covers boundary
  inspection and table rendering.

---

## 4. Evaluation methodologies for chunkers

Three layers, plus one cross-cutting axis.

### 4.1 Intrinsic (chunker only, no retrieval)

What you can compute without indexing anything:

- **Boundary precision/recall vs gold boundaries** — if you have a
  human-segmented gold set (rare). LumberChunker uses this on GutenQA
  to compare against ground-truth chapter boundaries.
- **Length statistics** — see §3.1.
- **Semantic cohesion** — see §3.4.
- **Coverage** — see §3.6.

These don't tell you which chunker is best for retrieval, but they
diagnose whether a chunker is *broken*.

### 4.2 Retrieval-grounded (chunker + index, no generator)

The most cost-effective eval. You need a (query, gold-spans) testset.

- **Document-level recall@k / hit@k / MRR@k** — standard IR metrics
  treating each chunk as a document. Easy to compute, but biases
  toward chunkers that produce more chunks (more chances to hit).
- **Token-level recall / precision / IoU** ([Chroma][chroma]) — the
  cleanest comparison across chunkers with different chunk sizes.
  Treat retrieved chunks and gold-span tokens as bounding boxes:
  - `recall  = |gold ∩ retrieved| / |gold|`
  - `precision = |gold ∩ retrieved| / |retrieved|`
  - `IoU = |intersection| / |union|`
  Recall measures coverage; IoU penalizes returning huge chunks for
  a small gold span. **This is the right metric to fairly compare a
  64-token chunker against a 1024-token one.**
- **Synthetic dataset generation** — when no labeled set exists.
  Chroma's recipe: GPT-4-Turbo generates queries from corpus and
  extracts the verbatim relevant excerpt; reject any query whose
  excerpt has no exact match. They produced 472 queries across five
  corpora (~328k tokens) this way.
- **NDCG@k** — for benchmarks with graded relevance (BEIR family).
  Most late-chunking and proposition-chunking papers report nDCG@10
  on FiQA, SciFact, NFCorpus, TREC-COVID, ArguAna.

### 4.3 End-to-end RAG (chunker + index + generator + judge)

What the user actually feels.

- **RAGAS metrics** ([Ragas docs][ragas-metrics]):
  - **Faithfulness** — % of generated claims grounded in retrieved
    context.
  - **Answer relevance** — does the answer address the question.
  - **Context precision** — did relevant chunks rank highly
    (precision@k weighted).
  - **Context recall** — did the retrieved context contain all
    information needed for the gold answer.
- **RAGCHECKER** ([NeurIPS 2024 D&B][ragchecker]) — finer-grained
  diagnosis (claim-level recall, hallucination, irrelevance) with a
  unified pipeline; useful when faithfulness alone is too coarse.
- **Per-question latency / cost** — chunkers that produce more or
  longer chunks change top-k cost downstream.

A useful published pattern (from chunk-size ablations):

| chunk_size | recall@5 | recall@20 | faithfulness | latency p95 |
|---|---|---|---|---|
| 150 | 61.5 | 70.3 | 88.1 | … |
| 300 | 70.3 | 77.6 | 91.2 | … |

Increasing chunk size or k typically improves recall and faithfulness
with diminishing returns — and always hurts precision and latency.

### 4.4 Cross-cutting axis: in-document vs in-corpus

Cited in §1 but worth restating as an evaluation requirement: **report
both regimes when comparing chunkers**.

- *In-corpus* (BEIR-style) — retrieve over many short docs; best
  query → doc match.
- *In-document* (GutenQA-style) — retrieve a span within a long doc;
  needle-in-haystack.

The literature strongly suggests these can have *different winners*
([taxonomy paper][taxonomy]); a single benchmark gives you a single
viewpoint.

---

## 5. Mapping to this repo

What's already in place vs. what's missing.

### 5.1 Chunkers shipped (`xrag/core/chunker/`)

| Provider | Family | Notes |
|---|---|---|
| `section_table` | Structure-based, layout-aware, parent/child | Char-budget on text children; tables get `pre_text`/`post_text`. |
| `section_token` | Structure-based + token-budgeted children | Backtick-only delimiter parsing; whitespace-token approximation; no sliding-window overlap (vs RAGFlow's `overlapped_percent`). |
| `title_hierarchy` | Multi-level structure-aware (regex-derived) | Flat output; ancestor titles inlined; designed to recover depth Unstructured collapses. |

The full design + when-to-use guide is in [`docs/chunker.md`](../chunker.md).
None of these are semantic/LLM-driven, late, or contextual — that's
the natural next axis to explore.

### 5.2 Eval today (`xrag/core/evaluation/`, `scripts/eval/`)

- `RagasEvaluator` runs faithfulness + answer_relevancy + context_precision
  (default), optionally context_recall — see `xrag/core/evaluation/ragas_eval.py`.
- Deterministic IR metrics (hit, recall, MRR@10) and num_match are
  stamped per run; runs append to `experiments/eval/experiments.jsonl`
  and roll up via `scripts/eval/compile_benchmark.py` into
  [`docs/BENCHMARK.md`](../BENCHMARK.md).
- Tracing: retrieve / rerank exposed as LangSmith child runs per eval
  question (commit `45c4c4b`).

What's covered: §4.3 (end-to-end RAG) and the standard slice of §4.2
(document-level recall / hit / MRR).

What's not covered:

- **Token-level IoU/precision** (Chroma-style) — the right metric to
  compare chunkers with different sizes head-to-head. Would need
  gold-span annotations on the testset (FinanceBench has them
  already; the home-built `testset` would need its `relevant_excerpts`
  expanded to char/token spans).
- **Intrinsic EDA** (§3) — no scripted descriptive pass exists.
  `chunk review` HTML covers visual inspection but not aggregate stats.
- **In-document vs in-corpus split** — current benchmarks are mixed;
  a per-document recall slice would expose the difference.

### 5.3 Implied gaps worth filling

1. **`chunk stats` CLI** — one-shot EDA over `chunks.json`: §3.1, §3.2,
   §3.5, §3.6 numbers in a JSON + Markdown summary. Cheap to build.
2. **Token-level IoU evaluator** — second `BaseEvaluator` provider
   alongside `RagasEvaluator`; consumes gold spans, emits
   recall/precision/IoU. Lets us A/B chunkers without paying RAGAS LLM
   cost.
3. **Late-chunking experiment** — implementable as a new chunker that
   defers embedding to indexing time and uses jina-v3 (or any
   long-context encoder); requires a small change to the
   indexing→embedding interface so the chunker can hand spans rather
   than embedded chunks.
4. **Contextual-retrieval augmentation** — orthogonal to the chunker;
   slots in between chunking and embedding/BM25 indexing.
5. **Semantic / ClusterSemantic chunker** — shortest path to a
   non-structural baseline, useful as the "high-IoU" comparison point.

---

## 6. Recommendations for the next experiments

Smallest unit of useful work, ordered by ROI for this repo:

1. **Run a `chunk stats` pass** over the three current chunkers on the
   IR corpus and FinanceBench. Catalog token distributions, heading
   depth, table fraction, family fan-out. Cost: hours; will surface
   pathologies before the next eval.
2. **Add a token-level IoU evaluator** and re-score the existing
   benchmark runs. Settles whether `title_hierarchy`'s flat-but-large
   leaves are actually retrieving useful spans or just over-covering.
3. **Add a semantic-baseline chunker** (ClusterSemantic-style or a thin
   wrapper around LangChain's SemanticChunker). Compare against
   structure-based chunkers on the same testset. Expectation per
   [taxonomy paper][taxonomy] and [Chroma][chroma]: structure wins on
   in-corpus; consider adding GutenQA-style in-document QA before
   declaring it.
4. **Pilot late chunking** on the IR corpus only after (3). It's the
   highest-upside but largest-blast-radius change (touches indexing).
5. **Contextual retrieval** as a non-chunking lever — likely the
   biggest wins per [Anthropic][anthropic-cr] (49–67% failure-rate
   drop), independent of which chunker is chosen.

LumberChunker, agentic chunkers, and MoG are interesting but have a
high cost-to-benefit on this corpus (well-structured financial
filings); deprioritize until structure-based + contextual retrieval is
exhausted.

---

## Sources

[taxonomy]: https://arxiv.org/html/2602.16974
[chroma]: https://research.trychroma.com/evaluating-chunking
[lumber-paper]: https://arxiv.org/abs/2406.17526
[late-chunking]: https://jina.ai/news/late-chunking-in-long-context-embedding-models/
[late-arxiv]: https://arxiv.org/abs/2409.04701
[anthropic-cr]: https://www.anthropic.com/news/contextual-retrieval
[chunkrag]: https://arxiv.org/html/2410.19572v5
[mog]: https://arxiv.org/abs/2406.00456
[topo]: https://arxiv.org/html/2603.18409
[hidoc]: https://arxiv.org/html/2505.10413v1
[systematic]: https://arxiv.org/html/2603.06976
[rethinking]: https://arxiv.org/html/2505.21700v2
[vision-chunk]: https://arxiv.org/html/2506.16035v1
[gdai-layout]: https://cloud.google.com/document-ai/docs/layout-parse-chunk
[superlinked]: https://superlinked.com/vectorhub/articles/semantic-chunking
[llama-semantic]: https://developers.llamaindex.ai/python/examples/node_parsers/semantic_chunking/
[ragas-metrics]: https://docs.ragas.io/en/v0.1.21/concepts/metrics/
[ragchecker]: https://proceedings.neurips.cc/paper_files/paper/2024/file/27245589131d17368cccdfa990cbf16e-Paper-Datasets_and_Benchmarks_Track.pdf
[ragxplorer]: https://github.com/gabrielchua/RAGxplorer
[ragxplorer-repo]: https://github.com/gabrielchua/RAGxplorer
[hf-chunk-viz]: https://huggingface.co/spaces/m-ric/chunk_visualizer
[mlplus]: https://machinelearningplus.com/gen-ai/optimizing-rag-chunk-size-your-definitive-guide-to-better-retrieval-accuracy/

- Beyond Chunk-Then-Embed: A Comprehensive Taxonomy and Evaluation of
  Document Chunking Strategies for Information Retrieval — <https://arxiv.org/html/2602.16974>
- Chroma — Evaluating Chunking Strategies for Retrieval — <https://research.trychroma.com/evaluating-chunking>
  (companion code: <https://github.com/brandonstarxel/chunking_evaluation>)
- LumberChunker (Duarte et al., EMNLP 2024 Findings) — <https://arxiv.org/abs/2406.17526>
- Late Chunking (Jina, arXiv 2409.04701) — <https://jina.ai/news/late-chunking-in-long-context-embedding-models/>
- Anthropic — Contextual Retrieval — <https://www.anthropic.com/news/contextual-retrieval>
- ChunkRAG — <https://arxiv.org/html/2410.19572v5>
- Mix-of-Granularity (MoG / MoGG) — <https://arxiv.org/abs/2406.00456>
- TopoChunker — <https://arxiv.org/html/2603.18409>
- Hierarchical Document Refinement — <https://arxiv.org/html/2505.10413v1>
- A Systematic Investigation of Document Chunking Strategies and
  Embedding Sensitivity — <https://arxiv.org/html/2603.06976>
- Rethinking Chunk Size for Long-Document Retrieval — <https://arxiv.org/html/2505.21700v2>
- Vision-Guided Chunking — <https://arxiv.org/pdf/2506.16035>
- Google Document AI layout parser — <https://cloud.google.com/document-ai/docs/layout-parse-chunk>
- Superlinked / VectorHub — Semantic Chunking — <https://superlinked.com/vectorhub/articles/semantic-chunking>
- LlamaIndex Semantic Chunker — <https://developers.llamaindex.ai/python/examples/node_parsers/semantic_chunking/>
- Ragas metric concepts — <https://docs.ragas.io/en/v0.1.21/concepts/metrics/>
- RAGCHECKER — <https://proceedings.neurips.cc/paper_files/paper/2024/file/27245589131d17368cccdfa990cbf16e-Paper-Datasets_and_Benchmarks_Track.pdf>
- RAGxplorer — <https://github.com/gabrielchua/RAGxplorer>
- HF Chunk Visualizer — <https://huggingface.co/spaces/m-ric/chunk_visualizer>
- MachineLearningPlus — Optimizing RAG Chunk Size — <https://machinelearningplus.com/gen-ai/optimizing-rag-chunk-size-your-definitive-guide-to-better-retrieval-accuracy/>
