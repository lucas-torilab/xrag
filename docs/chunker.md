# Chunker

This document describes the chunking subsystem used by `rag-cli chunk prepare`.

Chunking is the stage after parser preprocessing:

```text
parsed/unstructured_elements.json
  -> normalized/elements.json
  -> chunked/chunks.json
```

The chunker reads normalized parser elements and writes retrieval-ready chunk records. It does not
build an index.

## CLI

Default command:

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/<run_id>/normalized/elements.json
```

Use a strategy config:

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/<run_id>/normalized/elements.json \
  --config configs/chunker.yml
```

Write to a specific output directory:

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/<run_id>/normalized/elements.json \
  --config configs/chunker.yml \
  --output-dir data/artifacts/<run_id>/chunked
```

Output:

```text
data/artifacts/<run_id>/chunked/
└── chunks.json
```

## Code Layout

Chunkers live under `src/core/chunker/`:

```text
src/core/chunker/
├── base.py
├── factory.py
├── section_table.py
├── ragflow.py
└── table_markdown.py
```

Responsibilities:

- `base.py`: shared `BaseChunker` interface
- `factory.py`: resolves configured provider names
- `section_table.py`: repo-native section-aware strategy
- `ragflow.py`: RAGFlow-inspired token and parent-child strategy
- `table_markdown.py`: converts HTML tables to Markdown table text

The orchestration pipeline is:

```text
src/pipelines/chunk_prepare.py
```

## Config

The chunker uses the same provider-style config shape as other subsystems.

Default section_table strategy:

```yaml
chunker:
  provider: section_table
  options: {}
```

RAGFlow-inspired strategy:

```yaml
chunker:
  provider: ragflow
  options:
    chunk_token_size: 128
    delimiters:
      - "\n"
    children_delimiters:
      - "\n\n"
    use_parent_child: true
    table_context_size: 64
```

Existing config files:

- [`configs/chunker.yml`](/data/lucas/projects/rag/ir_v2/configs/chunker.yml)
- [`configs/chunker-ragflow.yml`](/data/lucas/projects/rag/ir_v2/configs/chunker-ragflow.yml)

## Strategies

### `section_table`

The `section_table` strategy is the repo-native section-aware chunker.

It produces:

- parent `section` chunks
- child `text` chunks
- child `table` chunks

Behavior:

- tracks `Title` and `Header` elements as a heading path
- groups adjacent narrative/list text under the active heading
- keeps each table as its own first-class retrieval chunk
- attaches nearby text to table chunks as `pre_text` and `post_text`
- preserves provenance through `source_element_ids`
- records `chunk_strategy: "section_table"` on generated chunks

Use this strategy when:

- you want stable structure over token-level splitting
- you want tables preserved as explicit chunks
- you want a simple baseline for indexing and eval

### `ragflow`

The `ragflow` strategy is inspired by RAGFlow's general chunker behavior.

It produces:

- parent `section` chunks
- token-sized child `text` chunks
- child `table` chunks with table context windows

Behavior:

- creates larger parent chunks around section groups
- creates smaller child chunks for retrieval
- supports delimiter-based child splitting
- keeps tables as table chunks
- attaches surrounding text to tables using `table_context_size`
- records `chunk_strategy: "ragflow"` on generated chunks

Use this strategy when:

- you want to test parent-child retrieval
- you want token-sized child chunks
- you want behavior closer to RAGFlow's context-window approach for tables

## Chunk Output Schema

Every chunk record includes:

- `chunk_id`
- `doc_id`
- `chunk_strategy`
- `chunk_type`
- `heading_path`
- `content`
- `source_element_ids`
- `page_number`
- `parent_chunk_id`

Section chunks also include:

- `child_chunk_ids`

Table chunks also include:

- `table_html`
- `table_text`
- `table_text_markdown`
- `pre_text`
- `post_text`

RAGFlow text and table child chunks also include:

- `token_count` on child chunks where available

## Table Fields

Table chunks intentionally preserve multiple table representations.

### `table_html`

High-fidelity HTML representation from normalized parser metadata.

Use for:

- visual review
- future rendering
- debugging source extraction

### `table_text`

Readable plain text representation.

Use for:

- baseline retrieval text
- logs
- quick inspection

### `table_text_markdown`

Markdown table derived from `table_html`.

Use for:

- prompts
- dataset generation
- LLM-based answer generation
- eval review

Example:

```md
| Cash | $4,431,280 | $7,351,900 |
| --- | --- | --- |
```

If `table_html` is missing or cannot be parsed, the chunker falls back to `table_text`.

## Example Output

Example text chunk:

```json
{
  "chunk_id": "avatar_comments_doc:chunk:7",
  "doc_id": "avatar_comments_doc",
  "chunk_type": "text",
  "heading_path": ["NOTES TO CONSOLIDATED FINANCIAL STATEMENTS"],
  "content": "The Company accounts for digital assets as indefinite-lived intangible assets.",
  "source_element_ids": ["element-1"],
  "page_number": 12,
  "parent_chunk_id": "avatar_comments_doc:chunk:6"
}
```

Example table chunk:

```json
{
  "chunk_id": "avatar_comments_doc:chunk:12",
  "doc_id": "avatar_comments_doc",
  "chunk_type": "table",
  "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
  "content": "Section: CONSOLIDATED BALANCE SHEETS\n\nTable:\nCash | $4,431,280 | $7,351,900",
  "source_element_ids": ["table-element-1"],
  "page_number": 8,
  "parent_chunk_id": "avatar_comments_doc:chunk:11",
  "table_html": "<table>...</table>",
  "table_text": "Cash | $4,431,280 | $7,351,900",
  "table_text_markdown": "| Cash | $4,431,280 | $7,351,900 |\n| --- | --- | --- |",
  "pre_text": "",
  "post_text": "Giving retroactive effect to the issuance of 1 ordinary share..."
}
```

## Current Limitations

- The Markdown conversion is intentionally simple and does not preserve rowspan/colspan semantics.
- `section_table` uses structural grouping, not strict token budgeting.
- `ragflow` estimates token counts with a lightweight local heuristic.
- Missing page numbers remain an upstream extraction/preprocessing issue.
- Table semantic repair is not handled here. It belongs in preprocessing.

## Recommended Use

For first-pass indexing and eval:

1. Run `parser preprocess`.
2. Run `chunk prepare` with `configs/chunker.yml`.
3. Run `chunk prepare` again with `configs/chunker-ragflow.yml`.
4. Compare retrieval and eval quality across both chunk strategies.

Recommended indexing text for table chunks:

- use `content` for the main searchable text
- keep `table_text_markdown` available for prompts and answer generation
- keep `table_html` for review/debug rendering
