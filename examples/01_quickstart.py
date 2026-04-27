"""Quickstart: ingest one document, ask one question.

Defaults match the MVP 3 best config (parser=unstructured:fast,
chunker=section_table, enrichment=auto_keywords+auto_questions,
hybrid retrieval with mvp3 candidate counts, rerank off). Only the
Qdrant location and ``generation=`` are specified explicitly.

Required env: ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag

DOC_PATH = Path("data/raw/ir_document/F1-file.docx")
COLLECTION = "ir_quickstart"


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/01_quickstart",
        generation="openai:gpt-4.1-nano",
    )
    try:
        doc = await client.documents.ingest(DOC_PATH, collection=COLLECTION)
        print(f"ingested {doc.id} ({doc.chunk_count} chunks)")

        result = await client.rag.ask(
            query="What is this document about?",
            collection=COLLECTION,
        )
        print(f"\nanswer ({result.took_ms} ms, model={result.model}):")
        print(result.answer)
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
