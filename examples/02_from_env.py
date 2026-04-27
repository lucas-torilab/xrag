"""Build `Xrag` from environment variables.

Use this pattern in services that prefer environment-based config over
hard-coded constructor values.

Example shell setup:

    export XRAG_QDRANT_PATH=data/dev/xrag_examples/02_from_env
    export XRAG_DEFAULT_GENERATION=openai:gpt-4.1-nano
    export OPENAI_API_KEY=sk-...
"""

from __future__ import annotations

import asyncio

from xrag import Xrag

COLLECTION = "ir_quickstart"


async def main() -> None:
    client = Xrag.from_env()
    try:
        result = await client.rag.ask(
            query="Summarise the key risks discussed.",
            collection=COLLECTION,
            top_k=8,
        )
        print("== Answer ==")
        print(result.answer)
        print("\n== Top Chunks ==")
        print(f"count: {len(result.chunks)}")
        for hit in result.chunks[:3]:
            label = hit.metadata.get("section_title") or hit.text[:60]
            print(f"- score={hit.score:.3f}  label={label!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
