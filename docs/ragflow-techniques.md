# RAGFlow Techniques Survey

Survey of RAG pipeline techniques implemented in [RAGFlow](https://github.com/infiniflow/ragflow), checked out at `../external/ragflow/`. Organized by pipeline phase with file pointers for each technique.

All paths are relative to `external/ragflow/` unless otherwise noted.

---

## Ingestion

### Document Parsing (`deepdoc/parser/`)

| Technique | Description | Path |
|---|---|---|
| Vision PDF | OCR + layout-aware PDF parsing | `deepdoc/parser/pdf_parser.py` (`Pdf`, `VisionParser`) |
| Plain PDF | Fast text-only PDF parsing | `deepdoc/parser/pdf_parser.py` (`PlainParser`) |
| DOCX | Word docs with tables/images | `deepdoc/parser/docx_parser.py` |
| Excel / CSV | Multi-sheet spreadsheets | `deepdoc/parser/excel_parser.py` |
| PowerPoint | Slide text extraction | `deepdoc/parser/ppt_parser.py` |
| EPUB | E-book parsing | `deepdoc/parser/epub_parser.py` |
| Markdown | Structure-preserving MD parser | `deepdoc/parser/markdown_parser.py` |
| HTML | Web / HTML content | `deepdoc/parser/html_parser.py` |
| JSON | Structured JSON docs | `deepdoc/parser/json_parser.py` |
| Text | Plain text | `deepdoc/parser/txt_parser.py` |
| MinerU | MinerU parser integration | `deepdoc/parser/mineru_parser.py` |
| Docling | Docling integration | `deepdoc/parser/docling_parser.py` |
| TCADP | TCADP parser | `deepdoc/parser/tcadp_parser.py` |
| PaddleOCR | PaddleOCR-based parsing | `deepdoc/parser/paddleocr_parser.py` |
| Resume | Multi-step resume extraction | `deepdoc/parser/resume/` |
| Figure | Figure / image extraction | `deepdoc/parser/figure_parser.py` |

### Vision / OCR (`deepdoc/vision/`)

| Technique | Description | Path |
|---|---|---|
| OCR | Text from images | `deepdoc/vision/ocr.py` |
| Tesseract OCR | Tesseract backend | `deepdoc/vision/t_ocr.py` |
| Layout recognizer | Document layout analysis | `deepdoc/vision/layout_recognizer.py` |
| Table structure recognizer | Detect table layouts | `deepdoc/vision/table_structure_recognizer.py` |
| Vision recognizer | Multi-modal figure / diagram understanding | `deepdoc/vision/recognizer.py`, `t_recognizer.py` |

### Domain Chunkers (`rag/app/`)

Per-document-type chunking strategies, each in its own file:

`naive`, `book`, `paper`, `laws`, `manual`, `qa`, `table`, `presentation`, `email`, `resume`, `picture`, `audio`, `one`, `tag`.

### Flow Chunkers (`rag/flow/chunker/`)

| Technique | Description | Path |
|---|---|---|
| Token chunker | Configurable size + overlap + custom delimiters | `rag/flow/chunker/token_chunker.py` |
| Hierarchical title chunker | Split by document heading hierarchy | `rag/flow/chunker/title_chunker/hierarchy_chunker.py` |
| Group-by-title chunker | Group chunks under titles / sections | `rag/flow/chunker/title_chunker/group_chunker.py` |

### Text Enrichment (`rag/nlp/`, `rag/prompts/`, `rag/app/`)

| Technique | Description | Path |
|---|---|---|
| RAG tokenizer | Full + fine-grained tokenization | `rag/nlp/rag_tokenizer.py` |
| Term weighting | IDF / TF-IDF term weights | `rag/nlp/term_weight.py` |
| Synonym expansion | Add synonyms to terms | `rag/nlp/synonym.py` |
| Auto-keyword extraction | LLM-generated keywords per chunk | `rag/prompts/generator.py::keyword_extraction` |
| Auto-question generation | LLM-generated questions per chunk | `api/db/services/dialog_service.py` (auto_questions) |
| Arabic / RTL normalization | `normalize_arabic_presentation_forms` | `rag/app/naive.py` |
| Metadata extraction | Per-document metadata | `api/db/services/doc_metadata_service.py`, `common/metadata_utils.py` |
| Tag / label extraction | Tag-based chunk labelling | `rag/app/tag.py` |
| Table-context augmentation | Attaches surrounding prose to table chunks | `rag/app/naive.py::append_context2table_image4pdf` |
| Image-context augmentation | Attaches surrounding prose to image chunks | `rag/app/naive.py::doc_tokenize_chunks_with_images` |

### Embedding Providers (`rag/llm/embedding_model.py`)

~27 providers: OpenAI, Azure, Builtin TEI, Ollama, Xinference, Jina Multi-Vec, Mistral, Bedrock, Gemini, NVIDIA, Cohere, Together, Voyage, QWen, Zhipu, Silicon Flow, Replicate, Volc Engine, BaiChuan, Youdao, LM Studio, PerfX Cloud, Upstage, Astraflow, LocalAI, Baidu Yiyan.

### Doc / Vector Stores (`rag/utils/`, `common/doc_store/`)

| Technique | Description | Path |
|---|---|---|
| Elasticsearch | Full-text + vector | `rag/utils/es_conn.py` |
| OpenSearch | Full-text + vector | `rag/utils/opensearch_conn.py` |
| Infinity | Native vector + fulltext engine | `rag/utils/infinity_conn.py` |
| OceanBase | Vector storage | `rag/utils/ob_conn.py` |
| Redis cache | Embedding / query cache | `rag/utils/redis_conn.py` |

### Graph / Hierarchical Indexing (dual-use — built at ingestion, used at retrieval)

| Technique | Description | Path |
|---|---|---|
| GraphRAG (general) | Entity + relationship extraction | `rag/graphrag/general/graph_extractor.py` |
| GraphRAG (light) | Lower-cost variant | `rag/graphrag/light/graph_extractor.py` |
| Entity resolution | Deduplicate / merge entities | `rag/graphrag/entity_resolution.py` |
| Community detection | Leiden-based graph clustering | `rag/graphrag/leiden.py` |
| Community reports | LLM summaries per community | `rag/graphrag/general/community_reports_extractor.py` |
| Mind-map extraction | Hierarchical topic maps | `rag/graphrag/general/mind_map_extractor.py` |
| Entity embedding | Embed entities for similarity | `rag/graphrag/entity_embedding.py` |
| RAPTOR | UMAP + GMM clustering + recursive summary tree | `rag/raptor.py` |
| Extraction LLM / embedding cache | Cache calls during indexing | `rag/graphrag/utils.py` |

---

## Retrieval

### Query Processing (`rag/nlp/query.py`, `rag/prompts/generator.py`, `rag/advanced_rag/`)

| Technique | Description | Path |
|---|---|---|
| FulltextQueryer | Term weighting + title / content / QA field boosting | `rag/nlp/query.py::FulltextQueryer.question` |
| Query-side synonym expansion | Expand tokens with synonyms | `rag/nlp/query.py`, `rag/nlp/synonym.py` |
| EN / ZH / fine-grained tokenization | Language-aware query tokens | `rag/nlp/query.py` |
| Cross-language query translation | Translate to target language(s) | `rag/prompts/generator.py::cross_languages` |
| Multi-query generation | Generate several query variants | `rag/prompts/generator.py::multi_queries_gen` |
| Tree-structured decomposition | Break complex questions into sub-question trees | `rag/advanced_rag/tree_structured_query_decomposition_retrieval.py` |
| KG query rewrite | Rewrite for entity / relation matching | `rag/graphrag/search.py::KGSearch.query_rewrite` |
| Entity-type sampling | Generate entity-type examples for queries | `rag/graphrag/utils.py::get_entity_type2samples` |

### Retrieval / Search (`rag/nlp/search.py`, `rag/graphrag/search.py`)

| Technique | Description | Path |
|---|---|---|
| Dense vector search | Cosine similarity on embeddings | `rag/nlp/search.py` (`MatchDenseExpr`) |
| Full-text / BM25 | Sparse term search via ES / Infinity | `rag/nlp/search.py` (`MatchTextExpr`) |
| Hybrid fusion | Dense + sparse fused scoring | `rag/nlp/search.py` (`FusionExpr`) |
| Tag / metadata / kb / doc-id filtering | Pre-filter candidates | `rag/nlp/search.py::get_filters`, `MetadataFilter` |
| Knowledge-graph search | Entity + relationship retrieval | `rag/graphrag/search.py` |
| Internet search | Tavily integration | `rag/advanced_rag/tree_structured_query_decomposition_retrieval.py` |
| Multi-document aggregation | Group results by document | `rag/nlp/search.py` |

### Reranking (`rag/llm/rerank_model.py`)

~18 providers: Jina, Xinference, LocalAI, NVIDIA, LM Studio, Cohere, Together, Silicon Flow, Baidu Yiyan, Voyage, QWen, HuggingFace, GPU Stack, Novita, Gitee, Ai302, JiekouAI, RAGcon.

### Advanced Retrieval Strategies

| Technique | Description | Path |
|---|---|---|
| RAPTOR tree retrieval | Traverse recursive-summary tree index | `rag/raptor.py` |
| Tree-structured decomposition + iterative retrieval | Sub-question → retrieve → combine | `rag/advanced_rag/tree_structured_query_decomposition_retrieval.py` |
| Deep research | Multi-depth iterative retrieve / reflect loop | `rag/advanced_rag/tree_structured_query_decomposition_retrieval.py::research` |
| Sufficiency check | LLM decides whether to keep searching | `rag/prompts/generator.py::sufficiency_check` |

### Context Construction & Generation (`rag/prompts/`, `api/db/services/dialog_service.py`)

| Technique | Description | Path |
|---|---|---|
| `kb_prompt` | Format retrieved chunks into prompt | `rag/prompts/generator.py` |
| Citation prompt | Inject citation instructions | `rag/prompts/citation_prompt.md`, `generator.py` |
| `full_question` | Rewrite with conversation history | `rag/prompts/generator.py` |
| `message_fit_in` | Token-budget truncation | `rag/prompts/generator.py` |
| Memory integration | Inject chat memory | `api/db/services/dialog_service.py::memory_prompt` |
| Multi-turn refinement | Improve answers across turns | `rag/prompts/generator.py::refine_multiturn` |
| Self-reflection / correction | LLM reviews and corrects | `rag/prompts/reflect.md` |
| Related-question generation | Follow-up questions | `rag/prompts/related_question.md` |
| Summary prompts | Chunk / memory summaries | `rag/prompts/summary4memory.md`, `ask_summary.md` |
| Structured answer formatting | Markdown / JSON structuring | `api/db/services/conversation_service.py::structure_answer` |
| Vision LLM figure description | Describe figures via VLM | `rag/prompts/vision_llm_figure_describe_prompt.md` |

### Chat / Generation Providers (`rag/llm/chat_model.py`)

40+ providers: OpenAI, Azure, Mistral, LM Studio, LocalAI, Ollama, Gemini, Xinference, HuggingFace, ModelScope, Volc Engine, BaiChuan, Baidu Yiyan, Spark, Astraflow, Replicate, Lepton, Cohere, Together, QWen, Zhipu, Avian, N1n, Token Pony, RAGcon, etc.

Other generation modalities: TTS (`rag/llm/tts_model.py`), sequence-to-text (`rag/llm/sequence2txt_model.py`).

---

## Agentic RAG (`agent/`, `rag/flow/`, `mcp/`)

- Component-based workflow canvas — `agent/component/`
- Tool calls — `agent/tools/retrieval.py`
- Loop / iteration — `agent/component/loop.py`
- Code-execution sandbox
- Human-in-the-loop interrupts
- MCP integration for external data sources — `mcp/`

---

## Cross-Cutting

| Technique | Description | Path |
|---|---|---|
| Langfuse tracing | Observability | `api/db/services/langfuse_service.py` |
| Chunk feedback loop | User feedback on chunk quality | `api/db/services/chunk_feedback_service.py` |
| LLM / embedding response caching | Reuse prior completions | `rag/graphrag/utils.py` |
| Token accounting | Usage / cost tracking | `common/token_utils.py` |

---

## Key Reference Files

- Domain chunkers — `rag/app/`
- Format parsers — `deepdoc/parser/`
- Flow chunking — `rag/flow/chunker/`
- Query construction — `rag/nlp/query.py`
- Hybrid search — `rag/nlp/search.py`
- Knowledge-graph search — `rag/graphrag/search.py`
- LLM integrations — `rag/llm/chat_model.py`, `embedding_model.py`, `rerank_model.py`
- Prompt generation — `rag/prompts/generator.py`
- Chat orchestration — `api/db/services/dialog_service.py`
- GraphRAG — `rag/graphrag/`
- RAPTOR — `rag/raptor.py`
