# Chunking Plan

## Summary

The next stage after raw parser JSON and preprocessing should be a chunk-preparation workflow that
builds retrieval units from `normalized/elements.json`.

For mixed text-plus-table financial documents, the chunker should not flatten everything into plain
prose. Tables need to remain first-class chunks with nearby textual context attached.

This recommendation is based on:

- RAGFlow's structure-aware chunking direction
- the local survey of FinanceBench, T2-RAGBench, and FinDER

## Inputs And Outputs

### Input

- `parsed/unstructured_elements.json` for traceability
- `normalized/elements.json` as the main chunking input

### Output

A chunk artifact, for example:

- `chunked/chunks.json`

Each chunk should be a structured record rather than a plain string dump.

## External Reference: RAGFlow

RAGFlow is relevant because it treats chunking as a document-structure problem rather than only a
fixed-token windowing problem.

Observed upstream signals:

- It advertises template-based chunking and chunk visualization.
- Release `v0.23.0` added parent-child chunking.
- Release `v0.23.0` added configurable context windows for images and tables.
- Release `v0.20.4` improved Markdown parsing with AST support to avoid unintended chunking.
- There is also a known issue showing that headings and following tables can still be split apart,
  so heading-to-table attachment should be explicit in our design rather than assumed.

Practical takeaway:

- keep structural boundaries
- treat tables as their own retrieval units
- attach section context deliberately

References:

- https://github.com/infiniflow/ragflow
- https://github.com/infiniflow/ragflow/releases
- https://github.com/infiniflow/ragflow/issues/8044

## External Reference: Surveyed Dataset Shapes

### FinanceBench

FinanceBench is useful mainly for evidence and citation shape:

- page-grounded evidence text
- single-document analyst-style questions

It is less informative for chunk construction because it does not prescribe a special mixed
text-plus-table ingestion format.

### T2-RAGBench

T2-RAGBench is the strongest reference for mixed text-plus-table chunking.

Its rows keep:

- `pre_text`
- `table`
- `post_text`
- flattened `context`
- `page_number`

Practical takeaway:

- surrounding text should stay associated with the table
- but the table should still remain structurally distinct
- one lossy flat string is not the right primary representation

### FinDER

FinDER stores supporting evidence as text snippets in `references`.

Practical takeaway:

- retrieval should operate on chunk-like evidence units
- not only on full pages or full documents

Local references:

- [`docs/dataset-formats.md`](/data/lucas/projects/rag/ir_v2/docs/dataset-formats.md)
- [`docs/survey/datasets.md`](/data/lucas/projects/rag/ir_v2/docs/survey/datasets.md)

## Recommended Chunk Model

Use a hybrid chunk schema with at least two chunk types:

1. `text`
2. `table`

### Text chunks

Build text chunks by:

- preserving heading hierarchy
- merging adjacent narrative blocks under the same heading
- keeping list items with nearby explanatory text when appropriate

### Table chunks

Build table chunks by:

- keeping each logical table as its own chunk
- preserving cleaned table structure from preprocessing
- attaching nearby context without flattening the table away

Recommended attached context:

- `heading_path`
- optional `pre_text`
- optional `post_text`
- source element ids
- page number if available

## Parent-Child Strategy

Adopt parent-child chunking for retrieval.

### Parent chunk

Represents section context, for example:

- section title
- subsection title
- short summary or merged narrative context

### Child chunk

Represents the retrieval unit, for example:

- a paragraph group
- a single table

This lets retrieval find a specific table or paragraph while still preserving the surrounding
section context for answer generation.

## Proposed Chunk Schema

Each chunk record should include fields like:

- `chunk_id`
- `doc_id`
- `chunk_type`
- `heading_path`
- `content`
- `source_element_ids`
- `page_number`
- `parent_chunk_id`

Additional fields for table chunks:

- `table_html`
- `table_text`
- `table_text_markdown`
- `pre_text`
- `post_text`

Notes:

- `content` should be the main retrieval text
- for table chunks, `content` can be a readable normalized table text form
- `table_html` should be preserved for high-fidelity review or future rendering
- `table_text_markdown` should provide a Markdown-friendly table representation for prompts and eval tooling

## Retrieval-Oriented Rules

1. Do not flatten all tables into plain paragraph text only.
2. Do not index only full pages.
3. Keep heading-to-table association explicit.
4. Preserve table structure in at least one field.
5. Make chunk evidence citeable through `doc_id`, `source_element_ids`, and `page_number` when
   available.

## Non-Goals

Out of scope for the first chunking pass:

- final vector index implementation
- reranking strategy
- answer generation prompts
- semantic repair of malformed numeric values beyond preprocessing output

## Proposed Next CLI

Recommended next command:

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/<run_id>/normalized/elements.json
```

Possible output:

```text
data/artifacts/<run_id>/chunked/
└── chunks.json
```

Recommended strategy surface:

- `section_table`
  - section-aware repo chunker
  - preserves explicit text vs table chunks
- `section_token` (formerly `ragflow`)
  - token-budgeted parent-child chunking ported from RAGFlow's naive chunker
  - supports table context windows and optional parent-child child splitting
- `title_hierarchy`
  - multi-level title-tree chunker ported from RAGFlow's HierarchyTitleChunker
  - inlines ancestor titles into every leaf chunk

## Acceptance Criteria

The first implementation should demonstrate:

- text chunks grouped by heading path
- table chunks emitted separately from text chunks
- nearby narrative context attached to table chunks
- stable provenance metadata on every chunk
- chunk output that can later feed indexing without re-reading raw parser JSON
