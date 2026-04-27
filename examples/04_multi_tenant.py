"""Use one client across multiple tenants.

This example shows `client.for_tenant(...)`, which creates a tenant-bound
view for ingest and query calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag

DOC_A = Path("data/raw/ir_document/F1-file.docx")
DOC_B = Path("data/raw/ir_document/Pj_AVATAR_F_page_260205.docx")
COLLECTION = "ir_multitenant"


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/04_multi_tenant",
        generation="openai:gpt-4.1-nano",
    )
    try:
        acme = client.for_tenant("acme")
        globex = client.for_tenant("globex")

        await asyncio.gather(
            acme.documents.ingest(DOC_A, collection=COLLECTION),
            globex.documents.ingest(DOC_B, collection=COLLECTION),
        )

        acme_answer = await acme.rag.ask(
            query="Give a one-sentence summary.", collection=COLLECTION
        )
        globex_answer = await globex.rag.ask(
            query="Give a one-sentence summary.", collection=COLLECTION
        )
        print("== Tenant Answers ==")
        print(f"- tenant=acme    answer={acme_answer.answer}")
        print(f"- tenant=globex  answer={globex_answer.answer}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
