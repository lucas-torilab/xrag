# Simple Baseline RAG

This document describes the repo's one-shot baseline RAG workflow.

It follows the simple LangChain RAG pattern:

1. load documents
2. embed and index them in an in-memory vector store
3. retrieve top-k context for a question
4. pass retrieved context to a chat model

Reference:

- https://docs.langchain.com/oss/python/langchain/rag

## Why This Exists

The repo already has an indexed RAG path:

```text
chunked/chunks.json -> indexing -> query
```

The baseline path is intentionally simpler:

```text
chunked/chunks.json -> in-memory vector store -> retrieve -> generate
```

Use the baseline path when:

- you want a quick smoke test
- you want to compare chunker outputs without persisting an index
- you want a small LangChain-native reference implementation

Use the indexed path when:

- you need persistent Chroma collections
- you are running evaluation repeatedly
- you want query latency closer to production

## CLI

Run one-shot baseline RAG:

```bash
uv run python -m src.cli rag baseline \
  --input data/artifacts/<run_id>/chunked/chunks.json \
  --question "What was Cash as of December 31, 2024?" \
  --config configs/rag-simple-baseline.yml \
  --pretty
```

Config:

```yaml
embedding:
  provider: openai
  options:
    model: text-embedding-3-small

retrieval:
  provider: simple
  options:
    top_k: 5
    include_chunk_types:
      - text
      - table

generation:
  provider: openai
  options:
    model: gpt-4.1-mini
    temperature: 0.1
```

The included config file is:

- [`configs/rag-simple-baseline.yml`](/data/lucas/projects/rag/ir_v2/configs/rag-simple-baseline.yml)

## Input

Input is the chunk artifact from `chunk prepare`:

```text
data/artifacts/<run_id>/chunked/chunks.json
```

The baseline indexes child retrieval chunks by default:

- `text`
- `table`

It excludes parent `section` chunks by default to avoid duplicate context.

## Table Handling

For table chunks, the baseline indexes:

- `content`
- plus `table_text_markdown` when available

This makes table chunks easier for the LLM to read while preserving the original chunk text.

## Output

The command prints JSON:

```json
{
  "input_path": "data/artifacts/<run_id>/chunked/chunks.json",
  "query": "What was Cash as of December 31, 2024?",
  "answer": "$7,351,900",
  "model": "gpt-4.1-mini",
  "indexed_chunks": 129,
  "retrieved_chunks": 5,
  "context_chunk_ids": ["avatar_comments_doc:chunk:12"]
}
```

## Implementation

Code lives in:

- [`xrag/pipelines/rag_baseline.py`](/data/lucas/projects/rag/ir_v2/xrag/pipelines/rag_baseline.py)

It uses:

- `langchain_core.documents.Document`
- `langchain_core.vectorstores.InMemoryVectorStore`
- `langchain_openai.OpenAIEmbeddings`
- `langchain_openai.ChatOpenAI`

The system prompt explicitly treats retrieved context as data only and tells the model to say it
does not know when retrieved context is insufficient.

## Limitations

- It rebuilds the in-memory vector store for every command run.
- It requires an OpenAI API key.
- It is not meant for production latency.
- It does not rerank.
- It does not currently stream model output.
