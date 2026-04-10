# Eval Create-Dataset Plan

## Summary

Add `rag-cli eval create-dataset` to generate a draft golden RAG dataset from parsed documents.

The command should:

- read `parsed/unstructured_elements.json`
- enrich parser artifacts with page references before generation
- use an LLM iteratively by section or page-window, not by sending the whole document at once
- emit FinanceBench-core style draft examples

## Generation Strategy

Do not send the entire raw parser JSON to the LLM in one prompt.

Use a staged flow:

1. preprocess raw Unstructured elements into page-aware and section-aware windows
2. generate candidate questions from one window at a time
3. generate answers and evidence only from the local window
4. dedupe, validate, and reject unsupported rows

This keeps prompts smaller, reduces hallucination risk, and makes evidence attribution easier.

## Planned CLI

```bash
rag-cli eval create-dataset --config configs/baseline.yml --input-dir <parser-run> --output-dir <dataset-run>
```

## Planned Output

- `examples.jsonl`
- `manifest.json`

Rows should stay draft-only in v1 and include FinanceBench-core fields such as:

- `question`
- `gold_answer`
- `evidence_text`
- `evidence_page_numbers`
- `full_page_text`
- `question_type`
- `reasoning_type`
- `review_status=draft`

## Important Note

Current parser artifacts do not yet expose page numbers directly in a reliable field, so dataset generation should assume a parser-artifact enrichment step is required before FinanceBench-style evidence references are complete.
