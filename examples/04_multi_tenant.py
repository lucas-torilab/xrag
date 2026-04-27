"""Multi-tenant usage via ``client.for_tenant(tenant_id)``.

Same baseline client (best-of-MVP3 defaults + generation). Each tenant
gets a bound view that pre-applies ``tenant_id`` on every call, so
ingest and retrieve can never cross tenant boundaries — Qdrant is
filtered server-side and BM25 is filtered client-side after scoring.

Tenant-bound resources reject explicit ``tenant_id=`` overrides; use
the bare ``client.documents`` / ``client.retrievals`` / ``client.rag``
to operate across tenants.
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
        print(f"acme    : {acme_answer.answer}")
        print(f"globex  : {globex_answer.answer}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
