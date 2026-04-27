"""Use xrag for retrieval only.

Choose this pattern when your application already owns prompting and
answer generation, and you only want typed chunk retrieval from xrag.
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
        print("== Retrieved Chunks ==")
        for hit in result.chunks:
            print(
                f"- score={hit.score:.3f}  "
                f"document_id={hit.document_id}  chunk_id={hit.chunk_id}"
            )
            print(f"  text={hit.text[:120]!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
