# RAG Terms

This note defines the main terms used in this repo so naming stays consistent.

## Core Terms

- `RAG`
  Retrieval-Augmented Generation. A system that retrieves relevant context first, then uses that context to produce an answer or downstream artifact.

- `source`
  An input file or input location, such as a PDF, DOCX, or directory of documents.

- `ingest`
  A broad workflow term for bringing source data into the system. In many systems this can include parsing, cleaning, chunking, metadata extraction, and artifact writing.

- `parser`
  The component that reads source documents such as PDF or DOCX and converts them into structured content the pipeline can work with.

- `parsing`
  The specific step inside ingestion that transforms a raw source into a normalized document structure.

- `document`
  A normalized internal representation of one source file after parsing.

- `normalization`
  Converting parsed output from different providers into one shared internal document model.

- `chunk`
  A smaller unit derived from a parsed document. Chunks are what later indexing and retrieval stages work with.

- `chunking`
  The process of splitting a parsed document into chunks, usually while preserving useful structure such as headings or tables.

- `indexing`
  The stage that takes chunks and builds search structures such as vector indexes and sparse indexes.

- `embedding`
  A numeric vector representation of text or a chunk, used for semantic search.

- `vector store`
  A storage and query backend for embeddings, used for dense retrieval.

- `sparse index`
  A keyword-oriented index such as BM25, used for lexical retrieval.

- `retrieval`
  The process of finding the most relevant chunks for a query from one or more indexes.

- `reranking`
  A later scoring step that reorders retrieved results using a stronger but usually slower model.

- `artifact`
  Any persisted output of a pipeline stage, such as parsed documents, chunks, embeddings, manifests, or index metadata.

- `provider`
  A concrete implementation for one subsystem. Example: `unstructured`, `docling`, `qdrant`, `openai`.

- `factory`
  The module that selects and builds a provider from YAML config.

- `base`
  The abstract contract for one subsystem. Concrete providers implement the behavior defined here.

## Repo-Specific Naming

- `rag-cli parser`
  Runs the parsing pipeline. It reads source documents, calls the configured parser provider, then writes parsed artifacts and chunks.

- `rag-cli indexing`
  Runs the indexing pipeline. It reads chunk artifacts, computes embeddings, and builds configured indexes.

- `parser-only config`
  A YAML config that supports the parser pipeline but does not define indexing settings.

- `full config`
  A YAML config that defines both parser and indexing stages.

## Naming Rules

- Use `parser` for the concrete document-reading subsystem under `xrag/core/parser/`.
- Use `ingest` only as a broad concept if needed in docs, not as the main subsystem name.
- In this repo, `parser` is narrower and more precise than `ingest`.
- Use `provider` for concrete implementations.
- Use `base.py` for subsystem contracts.
- Use `factory.py` for config-to-provider selection.
- Use `artifact` for persisted stage outputs.
