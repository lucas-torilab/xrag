"""Smallest end-to-end `Xrag` example.

This script ingests one document, then asks one question against the
same collection. Use it as the default starting point for application
code.

Required environment:
    `OPENAI_API_KEY`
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
        print("== Ingest ==")
        print(f"document_id: {doc.id}")
        print(f"chunk_count: {doc.chunk_count}")

        result = await client.rag.ask(
            query="What is this document about?",
            collection=COLLECTION,
        )
        print("\n== Answer ==")
        print(f"model: {result.model}")
        print(f"latency_ms: {result.took_ms}")
        print(result.answer)
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
