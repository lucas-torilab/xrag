"""Pre-chunked input — ``documents.index_chunks``.

Skip parser/preprocess/chunker when the caller already has chunks
(another pipeline, custom code, migrated from a different RAG system).
Embedding + Qdrant upsert use the same MVP 3 defaults as the ingest
path. Validation runs first; malformed input raises ``XragChunksInvalid``
with per-chunk detail before any provider is called.
"""

from __future__ import annotations

import asyncio

from xrag import Chunk, Xrag, XragChunksInvalid

COLLECTION = "ir_prechunked"


def build_sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            id="rev-fy23",
            text="Revenue for FY-23 was $12.4M, up 8% YoY.",
            metadata={"section_title": "Financial Highlights", "page": 4},
            chunk_type="section",
        ),
        Chunk(
            id="opex-fy23",
            text="Operating expenses grew 5% to $9.1M, driven by R&D headcount.",
            metadata={"section_title": "Operating Costs", "page": 5},
            chunk_type="section",
        ),
        Chunk(
            id="risk-supply",
            text="Supply chain disruptions in Q3 caused a 2-week shipping delay.",
            metadata={"section_title": "Risks", "page": 11},
            chunk_type="paragraph",
        ),
    ]


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/05_index_chunks",
        generation="openai:gpt-4.1-nano",
    )
    try:
        try:
            doc = await client.documents.index_chunks(
                build_sample_chunks(),
                collection=COLLECTION,
                external_id="sample-fy23-v1",
                name="FY-23 highlights (pre-chunked)",
            )
        except XragChunksInvalid as exc:
            for err in exc.detail:
                print(f"  chunk[{err.index}].{err.field}: {err.message}  ({err.code})")
            raise

        print(f"indexed {doc.chunk_count} chunks under {doc.id}")

        result = await client.retrievals.search(
            query="how did revenue change in FY-23?",
            collection=COLLECTION,
            top_k=3,
        )
        for hit in result.chunks:
            print(f"  {hit.score:.3f}  {hit.text}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
