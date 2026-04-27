"""Retrieve without generating — ``client.retrievals.search``.

Same client construction as every other example (best-of-MVP3 defaults
+ generation). When the caller owns its own LLM stack, simply call
``retrievals.search`` and skip ``rag.ask``; you keep filters, top_k,
hybrid + RRF, and the typed :class:`ScoredChunk` result.
"""

from __future__ import annotations

import asyncio

from xrag import Xrag

COLLECTION = "ir_quickstart"


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/03_retrieve_only",
        generation="openai:gpt-4.1-nano",
    )
    try:
        result = await client.retrievals.search(
            query="revenue growth in FY-23",
            collection=COLLECTION,
            top_k=5,
            filter={"chunk_type": "section"},
        )
        for hit in result.chunks:
            print(f"{hit.score:.3f}  doc={hit.document_id}  chunk={hit.chunk_id}")
            print(f"        {hit.text[:120]!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
