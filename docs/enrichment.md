# Text Enrichment

This document describes the text-enrichment stage used by `rag-cli indexing`.

Enrichment runs after chunk preparation and before embedding:

```text
normalized/elements.json
  -> chunked/chunks.json
  -> enriched chunk retrieval text (in indexing)
  -> embeddings + vector store
```

The current implementation is intentionally narrow. The **default**
recipe (`configs/enrichment/all.yml`) is two RAGFlow-aligned enrichers:

- `auto_keywords`
- `auto_questions`

Two more are available **opt-in** (not in the default pipeline):

- `table_context` — sentence-trimmed pre/post text refresh for tables.
  The chunker already populates pre_text / post_text, so this is only
  useful when downstream LLM enrichers want a cleaner prompt input.
- `table_summary` — LLM-generated one-paragraph table summary.
  Currently regresses `num_match` on the pj-doc testset (see
  [`docs/indexing/table-summary-ablation.md`](indexing/table-summary-ablation.md)).
  Re-evaluate after TODO #13 (HTML→markdown converter) lands.

Original chunk `content` remains unchanged. Enrichment writes additional
RAGFlow-style fields such as:

- `content_with_weight`
- `important_kwd`
- `important_tks`
- `question_kwd`
- `question_tks`

## Config

Configure enrichment inside the same YAML used for `indexing`:

```yaml
enrichment:
  pipeline:
    - table_context
    - auto_keywords
    - auto_questions
  options:
    table_context:
      table_context_size: 64
    auto_keywords:
      model: gpt-4.1-mini
      topn: 3
    auto_questions:
      model: gpt-4.1-mini
      topn: 3
```

If `pipeline` is empty, indexing behaves as before and embeds plain chunk
`content`.

Ready-made configs live under [`configs/enrichment/`](/data/lucas/projects/rag/ir_v2/configs/enrichment):

- [`table-context.yml`](/data/lucas/projects/rag/ir_v2/configs/enrichment/table-context.yml)
- [`auto-keywords.yml`](/data/lucas/projects/rag/ir_v2/configs/enrichment/auto-keywords.yml)
- [`auto-questions.yml`](/data/lucas/projects/rag/ir_v2/configs/enrichment/auto-questions.yml)
- [`all.yml`](/data/lucas/projects/rag/ir_v2/configs/enrichment/all.yml)

## Preview Output

Use the enrichment preview script when you want to inspect enrichment output
without running embeddings or writing to the vector store.

Generate an enriched artifact:

```bash
uv run python scripts/enrichment/preview.py \
  --input data/artifacts/ir_document/chunked/chunks.json \
  --config configs/enrichment/table-context.yml
```

Or run preview + inspection together:

```bash
scripts/enrichment/run.sh \
  configs/enrichment/table-context.yml \
  data/artifacts/ir_document/chunked/chunks.json \
  table_context \
  table \
  5
```

`run.sh` now prints:

- selected config, input, and output path
- the selected inspection filter
- per-step enrichment progress from `preview.py`
- total elapsed time for the enrichment pass

Default output path:

- `data/artifacts/<run_id>/enriched/<config-name>.json`

Inspect selected fields:

```bash
uv run python scripts/enrichment/show_chunks.py \
  --input data/artifacts/ir_document/enriched/table-context.json \
  --feature table_context \
  --chunk-type table \
  --limit 5
```

Supported `show_chunks.py` filters:

- `--feature table_context`
- `--feature auto_keywords`
- `--feature auto_questions`
- `--feature all`
- `--chunk-type table`
- `--chunk-type text`
- `--chunk-type all`

`run.sh` positional arguments:

1. config path, default `configs/enrichment/table-context.yml`
2. input chunks path, default `data/artifacts/ir_document/chunked/chunks.json`
3. feature, default `all`
4. chunk type, default `all`
5. limit, default `5`

## Current Steps

### `table_context`

Adds nearby text to table retrieval text using a token budget, modeled on the
RAGFlow table-context path.

What it writes:

- `pre_text`
- `post_text`
- `content_with_weight`

For table chunks, `content_with_weight` is composed from:

1. section heading
2. pre-context
3. table text
4. post-context

This improves retrieval for table-heavy financial documents where row values
need surrounding narrative or statement headers.

### `auto_keywords`

Runs an LLM prompt modeled after RAGFlow keyword extraction and writes:

- `important_kwd`
- `important_tks`

`important_kwd` stores the extracted phrases as a list.
`important_tks` stores a tokenized text form for downstream retrieval logic.

### `auto_questions`

Runs an LLM prompt modeled after RAGFlow question generation and writes:

- `question_kwd`
- `question_tks`

`question_kwd` stores generated questions as a list.
`question_tks` stores a tokenized text form for downstream retrieval logic.

## How Indexing Uses It

During indexing:

- if `content_with_weight` exists, embeddings are built from it
- otherwise embeddings are built from the original `content`
- chunks are stored with enrichment metadata in Chroma so retrieval can inspect
  those fields later

Current retrieval in this repo does **not** yet port RAGFlow's fulltext field
weighting over `important_kwd`, `important_tks`, and `question_tks`.
The current benefit comes from:

- enriched table retrieval text
- persisted keyword/question metadata
- hybrid retrieval preferring `content_with_weight` when present

The preview script uses the same `xrag/core/enrichment/` pipeline as indexing.
It does not embed text or call the vector store.

## Related Files

- [`xrag/core/enrichment/`](/data/lucas/projects/rag/ir_v2/xrag/core/enrichment)
- [`scripts/enrichment/preview.py`](/data/lucas/projects/rag/ir_v2/scripts/enrichment/preview.py)
- [`scripts/enrichment/show_chunks.py`](/data/lucas/projects/rag/ir_v2/scripts/enrichment/show_chunks.py)
- [`xrag/pipelines/indexing.py`](/data/lucas/projects/rag/ir_v2/xrag/pipelines/indexing.py)
- [`docs/command.md`](/data/lucas/projects/rag/ir_v2/docs/command.md)
- [`docs/sub-plans/ragflow-port-plan.md`](/data/lucas/projects/rag/ir_v2/docs/sub-plans/ragflow-port-plan.md)
