"""Per-call overrides on the default best-of-MVP3 client.

The client itself stays minimal — same construction as every other
example. Per-call kwargs let you change behaviour for one ingest /
search without rebuilding providers:

- ``ingest(metadata=...)`` — attach domain metadata to the Document
- ``ingest(enrichment=("auto_keywords",))`` — narrow which enrichment
  stages run for one doc (defaults to ``auto_keywords + auto_questions``)
- ``ingest(keep_artifacts=True)`` — keep the ephemeral artifacts dir
  for inspection (path lands on ``Document.metadata["artifacts_dir"]``)
- ``search(filter=..., top_k=..., rerank=...)`` — narrow the candidate
  pool, change cardinality, toggle reranker (off by default per MVP 3
  finding — adds 6.6× latency for ~0 gain)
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
        print(f"ingested {doc.id} ({doc.chunk_count} chunks)")
        print(f"  artifacts kept at: {doc.metadata.get('artifacts_dir')}")

        result = await client.retrievals.search(
            query="capex breakdown",
            collection=COLLECTION,
            top_k=5,
            filter={"chunk_type": "table"},
        )
        for hit in result.chunks:
            print(f"  {hit.score:.3f}  {hit.metadata.get('section_title')!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
