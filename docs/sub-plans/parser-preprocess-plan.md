# Parser Preprocess Plan

## Summary

Add a standalone `rag-cli parser preprocess` workflow that reads saved raw Unstructured output, produces normalized elements JSON plus cleaned review HTML, and reports extraction gaps as structured warnings without modifying the raw parser artifact.

Defaults:

- standalone command, not auto-run from `rag-cli parser`
- outputs are normalized elements JSON plus preprocessed review HTML
- preprocessing steps are configurable by YAML
- `merge_table_columns` is disabled by default
- missing `page_number` and missing comments metadata are warnings, not hard failures
- raw `parsed/unstructured_elements.json` remains unchanged and is still the source-of-truth artifact

## CLI Contract

Command:

```bash
uv run python -m src.cli parser preprocess \
  --input data/artifacts/<run_id>/parsed/unstructured_elements.json \
  --config configs/preprocess.yml \
  --output-dir data/artifacts/<run_id>/normalized
```

Behavior:

- `--input` points to saved raw Unstructured JSON
- `--config` is optional and controls preprocess step toggles
- `--output-dir` is optional
- if `--output-dir` is omitted, outputs are written under a sibling `normalized/` directory next to the input file
- the command writes:
  - `normalized/elements.json`
  - `normalized/review.html`
- the command prints JSON to stdout with:
  - `input_path`
  - `output_dir`
  - `normalized_elements_path`
  - `review_html_path`
  - `warning_count`
  - `warnings`

## Normalization Rules

Apply transforms in this order:

1. `normalize_unicode(text)`

- replace `\u00a0` with regular space
- replace curly quotes with straight quotes
- replace en/em dashes with `-`
- collapse repeated whitespace after character replacement

2. `drop_decorative_elements(elements)`

- remove separator-only elements such as repeated `_` or `-`
- remove whitespace-only elements
- remove standalone `Note:` / `Notes:` elements only when they contain no substantive content beyond the label

3. `reclassify_bold_headings(elements)`

- if `type == "UncategorizedText"`
- and `metadata.emphasized_text_tags` contains `"b"`
- and `metadata.category_depth == 0`
- and normalized text is short enough to be a heading rather than a paragraph
- then convert the element to `Title`
- preserve `element_id`
- add normalization metadata describing the reclassification reason

Recommended heading heuristic:

- non-empty
- <= 120 chars
- not mostly numeric
- not decorative noise

4. `strip_image_base64(elements)`

- remove `metadata.image_base64`
- keep OCR text in `text`
- keep lightweight image metadata when present

5. `deduplicate_boilerplate(elements)`

- remove repeated short header/footer-like elements that recur across the document with identical normalized text
- initial heuristic:
  - repeated 3 or more times
  - short text, e.g. <= 80 chars
  - not a substantive sentence
  - common company/page-header style content such as `NEKSAI INC.`

6. `prefer_table_html(elements)`

- for `Table` elements, treat `metadata.text_as_html` as the canonical review representation
- generate cleaned plain text for the element `text` field from the HTML instead of preserving the flattened raw `text`
- use cleaned table HTML for `normalized/review.html`

Table cleaning rules for v1:

- drop fully empty rows
- drop columns that are empty across all rows after trimming
- merge accounting-style currency cells like `$` with the following numeric cell for display
- collapse duplicate adjacent header cells
- optionally collapse sparse header-only spacer columns when `merge_table_columns: true`
- preserve section rows such as `ASSETS`, `Current assets:`, and `CASH FLOWS FROM OPERATING ACTIVITIES:`

Example preprocess config:

```yaml
preprocess:
  steps:
    merge_table_columns: false
```

7. `normalize_data_source(elements)`

- strip or replace local ETL-only `metadata.data_source.url` values such as `file:///home/etl/...`
- preserve stable document identity using the existing `doc_id` context or normalization metadata

## Warning Policy

Emit structured warnings when preprocessing detects extraction gaps or applied cleanups.

Recommended warning codes:

- `missing_page_numbers`
- `missing_comments_metadata`
- `removed_boilerplate`
- `stripped_image_base64`
- `stripped_local_data_source`
- `table_cell_normalization_applied`
- `malformed_table_numeric_value`

Each warning item should contain:

- `code`
- `message`
- optional `count`
- optional `element_ids`

## Non-Goals

Out of scope for v1:

- mutating the raw parser artifact
- inventing `page_number` values
- recovering document comments not present in raw extraction
- creating a full normalized table row-schema artifact such as `tables.json`

## Tests And Acceptance

Required tests:

- unicode normalization
- decorative element filtering
- heading reclassification
- image base64 stripping
- boilerplate deduplication
- table HTML cleanup
- warning emission for missing page numbers and comments metadata
- CLI test for `parser preprocess`

Required live verification:

- run `parser preprocess` against `data/artifacts/ir_document/parsed/unstructured_elements.json`
- confirm `normalized/elements.json` and `normalized/review.html` are written
- confirm cleaned review HTML no longer renders `$` and amount as separate visible columns in the balance-sheet table
