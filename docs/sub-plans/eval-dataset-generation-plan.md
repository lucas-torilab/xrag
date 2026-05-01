# Eval Dataset Generation Plan

## Summary

We need a dataset generation workflow for financial-report RAG evaluation that works with:

- single-company long reports
- mixed narrative text and tables
- exact numeric answers
- chunk-level provenance
- multiple chunking strategies such as `section_table`, `section_token`, and `title_hierarchy`

Ragas is a viable option, but it should not be the only path. For this repo, the most practical
design is a provider-based dataset generation subsystem with multiple strategies:

- `ragas`
- `template`
- `hybrid`

Recommended default:

- `hybrid`

The hybrid approach combines deterministic table question generation with LLM-based narrative and
multi-hop question generation plus a validation pass. This gives better control over numeric and
table-heavy finance questions than pure synthetic generation.

## Goal

Add a reviewable and extensible dataset generation workflow that can produce gold-style evaluation
items from local chunk artifacts.

The workflow should:

- consume `chunked/chunks.json`
- preserve chunk-level evidence provenance
- support text-only, table-only, and text-plus-table questions
- support deterministic and synthetic generation modes
- support multiple chunking strategies as inputs

## Input Contract

Primary input:

- `chunked/chunks.json`

Each chunk includes (from `xrag/core/chunker/base.py`):

- `chunk_id` — format `{doc_id}:chunk:{index}`
- `doc_id`
- `chunk_strategy` — chunker strategy such as `"section_table"`, `"section_token"`, or `"title_hierarchy"`
- `chunk_type` — `"section"`, `"text"`, or `"table"`
- `heading_path` — list of heading breadcrumbs
- `content` — full combined text content
- `source_element_ids` — list of source element IDs
- `page_number` — integer or null
- `parent_chunk_id` — reference to parent section chunk
- `child_chunk_ids` — list of child chunk IDs (section chunks only)
- for table chunks:
  - `table_html` — HTML representation of table
  - `table_text` — normalized table text
  - `pre_text` — context text before the table
  - `post_text` — context text after the table

RAGFlow text and table child chunks additionally include:

- `token_count` — estimated token count (text and table chunks only)

Note: older artifacts may not include `chunk_strategy`; generators should keep the
`section_table` fallback for backward compatibility.

This should be the generation source of truth, not raw parser JSON.

## Output Contract

Recommended output artifact:

- `eval/testset.jsonl`

Optional provider-specific outputs:

- `eval/testset_ragas.jsonl`
- `eval/testset_template.jsonl`
- `eval/testset_hybrid.jsonl`

Each row should include:

- `example_id`
- `doc_id`
- `chunk_strategy`
- `question`
- `answer`
- `answer_type`
- `reasoning_type`
- `difficulty`
- `evidence_chunk_ids`
- `evidence_element_ids`
- `page_numbers`
- `metadata`

Recommended `metadata` fields:

- `generator_provider`
- `generator_model`
- `source_chunk_types`
- `heading_path`
- `validation_status`
- `notes`

## CLI and Config Design

### CLI Pattern

This command follows the standalone pattern used by `chunk prepare` and `parser preprocess`:

```bash
uv run python -m src.cli eval create-dataset \
  --input data/artifacts/<run_id>/chunked/chunks.json \
  --config configs/eval-dataset.yml \
  --output-dir data/artifacts/<run_id>/eval
```

It does not require a new `pipeline.mode` value. The command operates independently of the main
parser/indexing pipeline.

### Config Shape

Use a standalone config loader (like `load_chunker_config`) rather than embedding in `AppConfig`.

Recommended YAML shape:

```yaml
dataset_generation:
  provider: template    # template | ragas | hybrid
  options:
    max_questions_per_chunk: 3

llm:
  provider: openai
  model: gpt-4o
  temperature: 0.3
```

Recommended Pydantic models in `xrag/config/models.py`:

```python
class LlmConfig(BaseModel):
    """LLM provider settings for generation and validation."""
    model_config = ConfigDict(extra="forbid")

    provider: str = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.3
    options: dict[str, Any] = Field(default_factory=dict)


class DatasetGenerationConfig(BaseModel):
    """Config for eval dataset generation."""
    model_config = ConfigDict(extra="forbid")

    dataset_generation: ProviderConfig
    llm: LlmConfig = Field(default_factory=LlmConfig)
```

Add a loader in `xrag/config/loader.py`:

```python
def load_dataset_generation_config(path: str | Path) -> DatasetGenerationConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text()) or {}
    return DatasetGenerationConfig.model_validate(data)
```

### LLM Configuration

The `llm` config section is used by:

- `hybrid` provider — LLM generation of narrative/multi-hop questions and validation pass
- `ragas` provider — passed through to Ragas generator/critic LLM selection

The `template` provider does not use the `llm` section. It should be optional in the config and
only validated when the selected provider requires it.

Phase 1 (`template` only) does not need the `llm` section. Phase 2+ should require it.

### Dependencies

Already in `pyproject.toml`:

- `langchain>=0.3.0` — used by Ragas provider for `Document` conversion

Need to add per phase:

- Phase 1: no new dependencies
- Phase 2: `ragas` (pulls in `langchain-openai` transitively)
- Phase 3: `openai` or `anthropic` (for direct LLM calls in hybrid provider)

Add these as optional dependency groups in `pyproject.toml`:

```toml
[project.optional-dependencies]
eval = ["ragas>=0.2.0"]
```

## Solution Options

### Option 1: Ragas-only

Use Ragas synthetic testset generation over pre-chunked inputs.

Recommended path:

- convert repo chunks to LangChain `Document`
- use Ragas `generate_with_chunks(...)`
- preserve chunk metadata in `Document.metadata`

Strengths:

- fastest path to broad synthetic QA coverage
- already designed for RAG testset generation
- supports pre-chunked data
- supports custom query distributions and personas

Weaknesses:

- weak by default for exact numeric finance questions
- generic generation may underperform on text-plus-table joins
- evidence quality may need extra validation
- not finance-native

Best use:

- broad synthetic baseline
- comparing chunking strategies
- bootstrapping narrative and multi-hop questions

### Option 2: Template-only

Generate questions deterministically from chunk metadata and table content.

Examples:

- exact value lookup from a table row and column
- year-over-year deltas
- comparisons across two periods
- section-title to value alignment

Strengths:

- high precision
- deterministic and repeatable
- best for numeric and table-heavy QA
- easy to validate automatically

Weaknesses:

- low linguistic diversity
- narrow coverage of analyst-style open-ended questions
- weak for abstract or multi-hop reasoning

Best use:

- table extraction QA
- numeric QA
- regression evals

### Option 3: In-house LLM generation only

Use prompts over selected chunk groups to generate:

- question
- answer
- evidence chunk ids
- reasoning type

Strengths:

- flexible
- easy to adapt to domain tone
- can produce realistic analyst-style prompts

Weaknesses:

- more hallucination risk
- weaker control over numeric correctness
- requires stronger validation

Best use:

- exploratory dataset creation
- narrative and cross-section questions

### Option 4: Hybrid

Combine deterministic generation and LLM generation with validation.

Recommended composition:

- template generation for table and numeric questions
- LLM generation for narrative and multi-hop questions
- second-pass validation over all generated items

Strengths:

- best balance of precision and coverage
- suited to financial reports
- preserves high quality for tables while still generating natural questions
- easier to review and tune than pure synthetic generation

Weaknesses:

- more implementation work
- requires provider orchestration and review rules

Best use:

- default production path for this repo

## Recommended Architecture

Use a provider-based subsystem:

```text
xrag/core/dataset_generation/
├── base.py
├── factory.py
├── ragas.py
├── template.py
└── hybrid.py
```

And a pipeline:

```text
xrag/pipelines/eval_create_dataset.py
```

CLI shape:

```bash
uv run python -m src.cli eval create-dataset \
  --input data/artifacts/<run_id>/chunked/chunks.json \
  --config configs/eval-dataset.yml
```

## Recommended Providers

### `ragas`

Behavior:

- converts chunk records into LangChain `Document`
- uses `generate_with_chunks(...)`
- stores chunk metadata into output rows

Recommended use in this repo:

- run once on `section_table` chunks
- run once on `section_token` chunks
- run once on `title_hierarchy` chunks
- compare resulting question mix and grounding

### `template`

Behavior:

- inspects table chunks and selected text chunks
- emits deterministic QA pairs

Recommended question classes:

- exact numeric lookup
- period comparison
- section-to-table grounding
- simple derived numeric questions when values are directly parseable

Recommended answer types:

- `numeric`
- `string`
- `boolean`

### `hybrid`

Behavior:

- runs template generation first
- runs LLM generation on selected chunk groups second
- runs validation last

Recommended question mix:

- `50%` deterministic table/numeric
- `30%` LLM single-hop narrative
- `20%` LLM multi-hop or text-plus-table

## Generation Units

The generator should not treat all chunks equally.

### Text generation units

Use:

- section chunk + child text chunk

For:

- definition questions
- explanation questions
- policy and narrative questions

### Table generation units

Use:

- table chunk alone
- table chunk + `pre_text`
- table chunk + `post_text`

For:

- exact numeric lookup
- comparison
- change-over-time questions
- text-plus-table join questions

### Multi-hop generation units

Use:

- table chunk + nearby section chunk
- multiple child chunks sharing one parent section
- note references plus statement tables when explicitly connected

For:

- analyst-style reasoning
- note-to-statement grounding
- cross-section factual synthesis

## Validation Layer

Every provider except possibly pure deterministic templates should support validation.

Validation pass should check:

- answer supported by evidence chunks
- evidence chunk ids exist
- answer type matches expected schema
- page numbers and element ids are present when possible
- no duplicate or trivial questions

Recommended validation statuses:

- `valid`
- `needs_review`
- `rejected`

Recommended validation methods:

1. rule-based checks
2. LLM-based evidence consistency check
3. optional deduplication or semantic similarity filtering

## Ragas-Specific Plan

Use Ragas as one provider, not the whole solution.

Recommended implementation:

1. read `chunked/chunks.json`
2. convert `text` and `table` chunks to LangChain `Document`
3. set:
   - `page_content = chunk["content"]`
   - metadata = chunk provenance
4. call `generate_with_chunks(...)`
5. map generated examples back into repo dataset schema

Recommended Ragas customizations:

- finance-specific personas:
  - equity analyst
  - auditor
  - CFO
  - retail investor
  - compliance reviewer
- custom query distribution:
  - single-hop specific
  - multi-hop specific
  - multi-hop abstract

Important limitation:

- Ragas should not be trusted alone for exact financial numeric QA without validation

## Template Provider Plan

Focus first on table chunks (`chunk_type == "table"`).

### Table Parsing Strategy

Each table chunk provides two representations:

- `table_html` — HTML table; preferred for structured parsing via an HTML table parser
- `table_text` — normalized plain text; fallback when HTML parsing fails

The template generator should:

1. parse `table_html` to extract a row/column grid
2. identify period headers from column headers (e.g., "December 31, 2024", "FY2023")
3. identify row labels from the first column (e.g., "Cash and cash equivalents", "Total revenue")
4. extract numeric values from the grid cells
5. use `heading_path` to contextualize the table (e.g., "Consolidated Balance Sheet")
6. use `pre_text` and `post_text` for note references or qualifying context

If `table_html` is missing or unparseable, fall back to regex extraction from `table_text`.

### Question Templates

1. exact value
- "What was `<label>` in `<period>`?"
- source: single cell lookup

2. comparison
- "Was `<label>` higher in `<period A>` or `<period B>`?"
- source: two cells in the same row

3. delta
- "How much did `<label>` change from `<period A>` to `<period B>`?"
- source: two cells, computed difference

4. section grounding
- "Which section reports `<label>`?"
- source: `heading_path` of the containing chunk

5. context join
- "What context is provided for `<table label>`?"
- source: `pre_text` or `post_text` of the table chunk

### Template Output Fields

Each generated item should include:

- `evidence_chunk_ids` — the `chunk_id` of the source table chunk
- `evidence_element_ids` — from `source_element_ids` of the chunk
- `page_numbers` — from `page_number` of the chunk
- `answer` — normalized answer string
- `answer_type` — `numeric`, `string`, or `boolean`
- `reasoning_type` — deterministic tag (e.g., `single_hop_table`, `table_compare`)

## Hybrid Provider Plan

This should be the default provider for the repo.

Pipeline:

1. generate deterministic table/numeric items
2. sample narrative and mixed chunk groups
3. ask LLM to generate grounded questions and answers
4. validate all outputs
5. deduplicate and score

Recommended question classes:

- `table_exact`
- `table_compare`
- `table_delta`
- `text_single_hop`
- `text_table_join`
- `section_multi_hop`

## Recommended Dataset Schema

Each final JSONL row should follow a stable schema like:

```json
{
  "example_id": "avatar_comments_doc:qa:0001",
  "doc_id": "avatar_comments_doc",
  "chunk_strategy": "section_table",
  "question": "What was Cash as of December 31, 2024?",
  "answer": "$7,351,900",
  "answer_type": "numeric",
  "reasoning_type": "single_hop_table",
  "difficulty": "easy",
  "evidence_chunk_ids": ["avatar_comments_doc:chunk:12"],
  "evidence_element_ids": ["abc123"],
  "page_numbers": [8],
  "metadata": {
    "generator_provider": "template",
    "source_chunk_types": ["table"],
    "validation_status": "valid"
  }
}
```

## Review Workflow

The first implementation should produce reviewable outputs.

Recommended review artifacts:

- generated JSONL dataset
- rejected examples JSONL
- summary report with counts by:
  - provider
  - reasoning type
  - answer type
  - chunk strategy
  - validation status

## Phased Rollout

### Phase 1

- implement `template` provider
- generate deterministic table QA only
- validate with rules only

### Phase 2

- implement `ragas` provider
- support pre-chunked inputs
- compare `section_table` vs `section_token` vs `title_hierarchy`

### Phase 3

- implement `hybrid` provider
- add LLM generation and validation
- add review summaries and filtering

## Acceptance Criteria

The reviewed solution should support:

- chunk-based input from this repo
- provider-based dataset generation
- exact evidence chunk references
- table-specific QA generation
- at least one synthetic provider
- at least one deterministic provider
- strategy comparison across `section_table`, `section_token`, and `title_hierarchy` chunkers

## Recommendation

Do not commit the repo to Ragas-only generation.

Recommended team decision:

- implement a provider-based dataset generation subsystem
- ship `template` first
- add `ragas` second
- make `hybrid` the target default

That keeps the repo aligned with financial-report QA reality:

- deterministic where correctness matters
- synthetic where diversity matters
- validated everywhere
