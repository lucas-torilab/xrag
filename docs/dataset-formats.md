# Dataset Formats

This document describes the local dataset formats currently stored under `data/datasets/`.

The goal is not to restate upstream benchmark papers. It is to document the exact files,
row shapes, and practical quirks we have in this repo after download.

## How to Inspect Them

Use the CLI:

```bash
uv run python -m src.cli dataset peek --dataset all --pretty
uv run python -m src.cli dataset peek --dataset financebench --samples 2 --pretty
uv run python -m src.cli dataset peek --dataset t2-ragbench --samples 2 --pretty
uv run python -m src.cli dataset peek --dataset finder --samples 2 --pretty
```

The examples below were derived from those local files.

## Dataset Root

All three datasets live under:

```text
data/datasets/
├── financebench/
├── t2-ragbench/
└── finder/
```

## FinanceBench

### Local Files

```text
data/datasets/financebench/
├── README.md
└── financebench_merged.jsonl
```

### Format

- One JSONL file
- Local row count: `150`
- This is the open-source subset, not the full private benchmark

### Top-Level Columns

- `financebench_id`
- `company`
- `doc_name`
- `question_type`
- `question_reasoning`
- `domain_question_num`
- `question`
- `answer`
- `justification`
- `dataset_subset_label`
- `evidence`
- `gics_sector`
- `doc_type`
- `doc_period`
- `doc_link`

### Evidence Structure

`evidence` is a list. Each evidence item contains:

- `doc_name`
- `evidence_page_num`
- `evidence_text`
- `evidence_text_full_page`

### Practical Notes

- This dataset is already close to the shape we want for a gold evaluation set.
- The evidence carries page-level provenance directly.
- Questions are often framed as analyst-style prompts over one filing.
- Answers are short and normalized as strings, often including currency symbols.

### Example Characteristics

- `company`: `3M`
- `doc_name`: `3M_2018_10K`
- `question`: asks for FY2018 capital expenditures from the cash flow statement
- `answer`: `$1577.00`

## T2-RAGBench

### Local Files

The local snapshot is large because it includes many supporting PDFs. The actual QA rows we
currently use are under:

```text
data/datasets/t2-ragbench/data/ConvFinQA/turn_0.jsonl
```

There is also a large `pdf/` tree inside the dataset snapshot referenced by `file_name`.

### Format

- One JSONL file in the current local subset we inspected
- Local row count in `turn_0.jsonl`: `3458`
- Local dataset size is much larger than the JSONL because it bundles the source PDFs

### Top-Level Columns

- `id`
- `context_id`
- `split`
- `question`
- `program_answer`
- `original_answer`
- `context`
- `table`
- `pre_text`
- `post_text`
- `file_name`
- `company_name`
- `company_symbol`
- `report_year`
- `page_number`
- `company_sector`
- `company_industry`
- `company_headquarters`
- `company_date_added`
- `company_cik`
- `company_founded`

### Practical Notes

- This is a retrieval-ready reformulation of table-heavy financial QA.
- Each row includes both a flattened `context` field and structured pieces:
  `pre_text`, `table`, and `post_text`.
- `file_name` points to a specific PDF page inside the dataset snapshot.
- `program_answer` and `original_answer` are both present; they appear aligned in sampled rows.
- This is useful for testing mixed text-plus-table question answering with page grounding.

### Example Characteristics

- `company_name`: `Jack Henry & Associates`
- `file_name`: `pdf/JKHY/2009/page_28.pdf`
- `question`: asks for net cash from operating activities
- `original_answer`: `206588.0`

## FinDER

### Local Files

```text
data/datasets/finder/
├── 10-k.zip
├── README.md
└── data/
    └── train-00000-of-00001.parquet
```

### Format

- One parquet label file
- One zip file containing source 10-K HTML documents
- Local row count in parquet: `5703`
- Local HTML count in zip: `497`

### Parquet Columns

- `_id`
- `text`
- `reasoning`
- `category`
- `references`
- `answer`
- `type`

### Field Semantics

- `_id`: example identifier
- `text`: the user-style question or prompt
- `reasoning`: boolean marker indicating whether reasoning is required
- `category`: broad topic grouping such as `Financials` or `Company overview`
- `references`: list of supporting source snippets
- `answer`: gold answer, often long-form
- `type`: reasoning or operation label such as `Subtract` or `Compositional`

### Practical Notes

- FinDER is more retrieval- and reasoning-oriented than FinanceBench.
- Answers are often longer and more explanatory.
- `references` is a list of text chunks, not a page-numbered evidence object.
- The source filing corpus is separate from the labels:
  labels live in parquet, while filings live in `10-k.zip`.
- The zip contains HTML files such as `10k/CAH.html`, `10k/META.html`, and many others.

### Example Characteristics

- `_id`: `b33fcee7`
- `category`: `Financials`
- `type`: `Subtract`
- `text`: asks for the delta in CBOE Data & Access Solutions revenue from 2021 to 2023
- `answer`: explanatory numerical answer with explicit calculation

## Comparison Summary

### FinanceBench

- Best fit for gold QA with page-grounded evidence
- Small local open subset
- Cleanest starting point for schema inspiration

### T2-RAGBench

- Best fit for text-plus-table QA
- Includes page-linked PDF assets
- Rows bundle contextual text and extracted table text together

### FinDER

- Best fit for realistic analyst-style reasoning prompts
- Labels are parquet, not JSONL
- Evidence is snippet-list based rather than page-object based

## Current Implications For Repo Work

- If we want one normalized repo-owned eval row schema, `FinanceBench` is the closest reference.
- `T2-RAGBench` suggests we should preserve separate fields for pre-table text, table text, and
  post-table text when possible.
- `FinDER` suggests we should support list-of-reference-snippets evidence, not only page-numbered
  evidence objects.
- Any future dataset normalization code should treat parquet support as a first-class requirement.
