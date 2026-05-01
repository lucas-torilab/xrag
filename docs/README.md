# Documentation Navigator

This directory is split by purpose. Start with the path that matches your current task.

## Build With The Library

If you are using `xrag` from Python code:

- [`../README.md`](../README.md): main library entrypoint with quickstart, `Xrag` usage, config, and example links.
- [`library.md`](library.md): dedicated Python library guide with task-based usage, config, examples, and error handling.
- [`../examples/`](../examples): runnable examples for quickstart, retrieve-only, multi-tenant use, pre-chunked indexing, export, and error handling.
- [`sub-plans/xrag-public-api.md`](sub-plans/xrag-public-api.md): detailed design for the high-level `Xrag` client and its resource methods.
- [`sub-plans/cleanup-tasks.md`](sub-plans/cleanup-tasks.md): open cleanup task tracker for the library + client SDK.

Recommended reading order for library users:

1. [`../README.md`](../README.md) for the fast entrypoint.
2. [`library.md`](library.md) for the dedicated Python library guide.
3. [`../examples/01_quickstart.py`](../examples/01_quickstart.py) for the smallest working app flow.
4. [`../examples/03_retrieve_only.py`](../examples/03_retrieve_only.py) if you already own generation outside xrag.
5. [`sub-plans/xrag-public-api.md`](sub-plans/xrag-public-api.md) if you need the full surface and design constraints.

## Run The Pipeline

- [`command.md`](command.md): complete CLI command reference.
- [`rag-baseline.md`](rag-baseline.md): simple one-shot RAG over local chunks.
- [`chunker.md`](chunker.md): chunking strategies, table fields, and chunk output schema.
- [`indexing.md`](indexing.md): conceptual 3-layer map of the indexing phase (vector, metadata, chunk design).
- [`enrichment.md`](enrichment.md): indexing-time text enrichment and RAGFlow-aligned fields.
- [`dataset-formats.md`](dataset-formats.md): supported benchmark dataset layouts.

Recommended reading order for a new run:

1. [`command.md`](command.md) for command syntax.
2. [`chunker.md`](chunker.md) before choosing a chunker (`section_table`, `section_token`, or `title_hierarchy`).
3. [`indexing.md`](indexing.md) for the 3-layer framing (vector / metadata / chunk design) behind the decisions below.
4. [`enrichment.md`](enrichment.md) if indexing should add retrieval-oriented fields before embedding.
5. [`rag-baseline.md`](rag-baseline.md) if testing retrieval without a persistent index.
6. [`dataset-formats.md`](dataset-formats.md) if running evaluation datasets.

## Understand The System

- [`terms.md`](terms.md): shared RAG vocabulary.
- [`plans.md`](plans.md): master roadmap and implementation status.
- [`sub-plans/parser-plan.md`](sub-plans/parser-plan.md): parser design.
- [`sub-plans/parser-preprocess-plan.md`](sub-plans/parser-preprocess-plan.md): parser preprocessing design.
- [`sub-plans/chunking-plan.md`](sub-plans/chunking-plan.md): chunking design and strategy comparison.
- [`sub-plans/ragflow-port-plan.md`](sub-plans/ragflow-port-plan.md): RAGFlow-aligned enrichment and retrieval roadmap.
- [`sub-plans/indexing-mvp3-plan.md`](sub-plans/indexing-mvp3-plan.md): MVP 3 — closes the remaining Phase-2 AnsRel gap (Gap 0: enable reranker + existing enrichers; Gap 1: parent expansion; Gap 2: span metadata; Gap 3: contextual summaries).
- [`sub-plans/indexing-backlog.md`](sub-plans/indexing-backlog.md): trigger-promoted items (ColBERT, late chunking, HyDE, multi-hop, agentic routing, structured domain fields, temporal ranking, embedding-model versioning, auto-merging retrieval, retrieved-context token optimization). Pulled into an active plan only when their trigger condition fires.
- [`sub-plans/cleanup-tasks.md`](sub-plans/cleanup-tasks.md): open task tracker for the library + client SDK cleanup work. Stable IDs (`LIB-NN`, `SDK-NN`, `INT-NN`), TDD steps, dependency edges. Closed tasks are deleted, not archived — git history is the audit trail.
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
- [`../configs/chunkers/section-table.yml`](../configs/chunkers/section-table.yml): default `section_table` chunker.
- [`../configs/chunkers/section-token.yml`](../configs/chunkers/section-token.yml): RAGFlow-inspired `section_token` chunker (parent + token-sized children).
- [`../configs/chunkers/title-hierarchy.yml`](../configs/chunkers/title-hierarchy.yml): multi-level `title_hierarchy` chunker.
- [`../configs/enrichment/`](../configs/enrichment): runnable enrichment scenarios for table context, keywords, questions, and all features together.
- [`../configs/rag-simple-baseline.yml`](../configs/rag-simple-baseline.yml): one-shot in-memory baseline RAG.
- [`../configs/rag-baseline.yml`](../configs/rag-baseline.yml): persistent indexing, query, and eval config.
- [`../configs/eval-dataset.yml`](../configs/eval-dataset.yml): eval dataset generation config.

## Which Doc Should I Open?

- Need the main Python library quickstart: [`../README.md`](../README.md).
- Need the full Python library guide: [`library.md`](library.md).
- Need a runnable `Xrag` example: [`../examples/`](../examples).
- Need the high-level client design: [`sub-plans/xrag-public-api.md`](sub-plans/xrag-public-api.md).
- Need the exact command: [`command.md`](command.md).
- Need to inspect parser output as HTML: [`command.md`](command.md#parser-review).
- Need to clean Unstructured JSON before chunking: [`command.md`](command.md#parser-preprocess) and [`sub-plans/parser-preprocess-plan.md`](sub-plans/parser-preprocess-plan.md).
- Need to understand table chunks: [`chunker.md`](chunker.md).
- Need to compare the three chunkers: [`chunker.md`](chunker.md#the-three-chunkers-at-a-glance) and [`sub-plans/chunking-plan.md`](sub-plans/chunking-plan.md).
- Need to understand indexing-time enrichment: [`enrichment.md`](enrichment.md).
- Need a quick RAG baseline: [`rag-baseline.md`](rag-baseline.md).
- Need benchmark dataset details: [`dataset-formats.md`](dataset-formats.md).
- Need roadmap or implementation status: [`plans.md`](plans.md).
