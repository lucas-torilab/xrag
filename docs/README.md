# Documentation Navigator

This directory is split by purpose. Start with the path that matches your current task.

## Run The Pipeline

- [`command.md`](command.md): complete CLI command reference.
- [`rag-baseline.md`](rag-baseline.md): simple one-shot RAG over local chunks.
- [`chunker.md`](chunker.md): chunking strategies, table fields, and chunk output schema.
- [`dataset-formats.md`](dataset-formats.md): supported benchmark dataset layouts.

Recommended reading order for a new run:

1. [`command.md`](command.md) for command syntax.
2. [`chunker.md`](chunker.md) before choosing `section_table` or `ragflow`.
3. [`rag-baseline.md`](rag-baseline.md) if testing retrieval without a persistent index.
4. [`dataset-formats.md`](dataset-formats.md) if running evaluation datasets.

## Understand The System

- [`terms.md`](terms.md): shared RAG vocabulary.
- [`plans.md`](plans.md): master roadmap and implementation status.
- [`sub-plans/parser-plan.md`](sub-plans/parser-plan.md): parser design.
- [`sub-plans/parser-preprocess-plan.md`](sub-plans/parser-preprocess-plan.md): parser preprocessing design.
- [`sub-plans/chunking-plan.md`](sub-plans/chunking-plan.md): chunking design and strategy comparison.
- [`sub-plans/eval-dataset-generation-plan.md`](sub-plans/eval-dataset-generation-plan.md): synthetic and benchmark dataset generation design.
- [`eval-create-dataset-plan.md`](eval-create-dataset-plan.md): eval dataset command plan.

## Research And Survey Notes

These are background references, not command docs:

- [`survey/datasets.md`](survey/datasets.md): dataset survey.
- [`survey/SOTA-RAG-for-financial-documents.md`](survey/SOTA-RAG-for-financial-documents.md): financial-document RAG survey.
- [`survey/claude-rag-survey.md`](survey/claude-rag-survey.md): alternate RAG survey notes.
- [`survey/grok-rag-survey.md`](survey/grok-rag-survey.md): alternate RAG survey notes.

## Config Map

- [`../configs/baseline.yml`](../configs/baseline.yml): parser and default pipeline config.
- [`../configs/preprocess.yml`](../configs/preprocess.yml): parser preprocessing toggles.
- [`../configs/chunker.yml`](../configs/chunker.yml): default `section_table` chunker.
- [`../configs/chunker-ragflow.yml`](../configs/chunker-ragflow.yml): RAGFlow-inspired chunker.
- [`../configs/rag-simple-baseline.yml`](../configs/rag-simple-baseline.yml): one-shot in-memory baseline RAG.
- [`../configs/rag-baseline.yml`](../configs/rag-baseline.yml): persistent indexing, query, and eval config.
- [`../configs/eval-dataset.yml`](../configs/eval-dataset.yml): eval dataset generation config.

## Which Doc Should I Open?

- Need the exact command: [`command.md`](command.md).
- Need to inspect parser output as HTML: [`command.md`](command.md#parser-review).
- Need to clean Unstructured JSON before chunking: [`command.md`](command.md#parser-preprocess) and [`sub-plans/parser-preprocess-plan.md`](sub-plans/parser-preprocess-plan.md).
- Need to understand table chunks: [`chunker.md`](chunker.md).
- Need to compare `section_table` vs `ragflow`: [`chunker.md`](chunker.md#strategies) and [`sub-plans/chunking-plan.md`](sub-plans/chunking-plan.md).
- Need a quick RAG baseline: [`rag-baseline.md`](rag-baseline.md).
- Need benchmark dataset details: [`dataset-formats.md`](dataset-formats.md).
- Need roadmap or implementation status: [`plans.md`](plans.md).
