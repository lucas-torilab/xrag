# Parser Plan

## Goal

Implement the parser pipeline for `rag-cli parser --config ...` using `unstructured` as the first provider.

This plan covers:

- parser provider shape
- Unstructured API integration
- artifact outputs
- parser artifact review output
- parser artifact preprocessing
- chunk preparation from normalized parser elements
- validation and tests

Related docs:

- `docs/sub-plans/parser-preprocess-plan.md` contains the detailed preprocessing design for normalized parser artifacts
- `docs/sub-plans/chunking-plan.md` contains the detailed chunking design for structured text and table retrieval units

## Scope

The parser pipeline is responsible for:

- reading source files from config
- calling the configured parser provider
- saving raw parser artifacts, manifest, and telemetry

The parser review workflow is responsible for:

- reading saved `parsed/unstructured_elements.json`
- reconstructing Unstructured elements from serialized JSON
- rendering a reviewable file such as HTML for manual inspection

The parser preprocess workflow is responsible for:

- reading saved `parsed/unstructured_elements.json`
- normalizing extracted elements for downstream review and indexing
- writing additive normalized artifacts without modifying raw parser output

The chunk preparation workflow is responsible for:

- reading saved `normalized/elements.json`
- producing parent-child chunk artifacts for retrieval
- preserving table structure and nearby context in chunk metadata
- supporting multiple chunker strategies through `xrag/core/chunker/`

It does not build vector or sparse indexes. That belongs to indexing.

## First Provider

First parser provider: `unstructured`

Use the Unstructured API through its Python SDK. Prefer the current on-demand jobs flow for local file processing.

Environment:

- required: `UNSTRUCTURED_API_KEY`
- optional: `UNSTRUCTURED_API_URL`

## Parser Subsystem Design

Files:

- `xrag/core/parser/base.py`
- `xrag/core/parser/factory.py`
- `xrag/core/parser/unstructured.py`

Contract:

- `BaseParser.run(sources, options) -> ParseBundle`

Factory behavior:

- `provider: unstructured` returns `UnstructuredParser`
- unknown providers fail with a clear config error

## Unstructured Implementation Plan

`xrag/core/parser/unstructured.py` should:

- build the SDK client from environment
- validate API key presence before making requests
- submit parsing work to Unstructured
- poll until completion or failure
- retrieve output payloads
- return raw Unstructured output keyed by `doc_id`

Suggested internal methods:

- `_build_client()`
- `_submit_job(...)`
- `_poll_job(...)`
- `_fetch_outputs(...)`
- `run(...)`

## Config Shape

Example baseline config:

```yaml
pipeline:
  name: baseline
  mode: parser_only
  artifact_dir: data/artifacts

sources:
  - path: data/raw/sample.docx
    doc_id: sample_report

parser:
  provider: unstructured
  options:
    mode: on_demand_job
    poll_interval_seconds: 2
    save_raw_output: true
```

Validation rules:

- `parser.provider` is required
- `UNSTRUCTURED_API_KEY` must exist when `parser.provider == "unstructured"`

CLI override:

- `rag-cli parser --config ... --output-dir <dir>` writes all parser artifacts under the provided directory
- if `--output-dir` is omitted, outputs are written under `pipeline.artifact_dir/<run_id>`
- `rag-cli parser review --input <path> --output-format html` renders saved parser output into an HTML review file
- if page metadata is missing in saved elements, parser review falls back to non-paged HTML so content is not dropped
- `rag-cli parser preprocess --input <path> [--config <yaml>] [--output-dir <dir>]` writes normalized parser artifacts for downstream review and indexing
- `rag-cli chunk prepare --input <path> [--output-dir <dir>]` writes structured chunk artifacts from normalized parser elements

## Artifact Outputs

The parser pipeline should write outputs under one run directory:

```text
data/artifacts/<run_id>/
├── manifest.json
├── parsed/
│   └── unstructured_elements.json
├── telemetry.json
```

Manifest should include:

- run id
- input sources
- parser provider
- parser output format
- output paths
- status

## Error Handling

Fail fast for:

- missing API key
- unsupported provider name
- missing source files
- Unstructured job failure
- invalid or empty parser output

Expose errors as structured pipeline results and clear CLI messages.

## Tests

- unit test parser factory selection
- unit test missing `UNSTRUCTURED_API_KEY`
- unit test parser pipeline manifest writing
- integration test `rag-cli parser --config ...` with mocked Unstructured client
- optional live test gated by env vars

## Sequence

Completed:

1. added parser base class and factory
2. added Unstructured parser provider
3. added artifact store support needed by parser pipeline
4. implemented `pipelines/parser.py`
5. added config validation for parser mode
6. added fast unit tests

Next:

1. keep parser output stable as `unstructured_raw`
2. use indexing to consume `parsed/unstructured_elements.json`
3. extend parser review to support selecting one `doc_id` from multi-document payloads
