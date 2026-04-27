"""Override ingest and retrieval behavior per call.

Use this when you want one shared client but need small request-specific
changes such as metadata, enrichment stages, filters, or artifact
retention.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag

DOC_PATH = Path("data/raw/ir_document/F1-file.docx")
COLLECTION = "ir_overrides"


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/08_per_call_overrides",
        generation="openai:gpt-4.1-nano",
    )
    try:
        doc = await client.documents.ingest(
            DOC_PATH,
            collection=COLLECTION,
            enrichment=("auto_keywords",),
            metadata={"source": "investor-relations", "year": 2023},
            keep_artifacts=True,
        )
        print("== Ingest ==")
        print(f"document_id: {doc.id}")
        print(f"chunk_count: {doc.chunk_count}")
        print(f"artifacts_dir: {doc.metadata.get('artifacts_dir')}")

        result = await client.retrievals.search(
            query="capex breakdown",
            collection=COLLECTION,
            top_k=5,
            filter={"chunk_type": "table"},
        )
        print("\n== Top Chunks ==")
        for hit in result.chunks:
            print(f"- score={hit.score:.3f}  section={hit.metadata.get('section_title')!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
