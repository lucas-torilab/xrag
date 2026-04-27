"""Build a client from environment variables.

``Xrag.from_env()`` reads the same defaults as ``Xrag(...)`` (best-of-MVP3
parser/chunker/enrichment/retrieval) and pulls the Qdrant location plus
provider strings from env. Use this in services that prefer 12-factor
config over hard-coded paths.

Example shell setup::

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
        print(result.answer)
        print(f"\n-- grounded by {len(result.chunks)} chunks --")
        for hit in result.chunks[:3]:
            print(f"  {hit.score:.3f}  {hit.metadata.get('section_title') or hit.text[:60]!r}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
