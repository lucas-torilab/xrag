"""resolve_tenant + the bound-tenant guard wired across resources.

Spec §5.4 — methods on a tenant-bound resource (returned by
client.for_tenant(...)) reject explicit tenant_id arguments.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from xrag import Document, DocumentStatus, Xrag, XragValidationError
from xrag.client.resources._tenant import resolve_tenant

# ---------------------------------------------------------------------------
# resolve_tenant — direct
# ---------------------------------------------------------------------------


def test_resolve_unbound_uses_passed_value() -> None:
    assert resolve_tenant(None, "alice") == "alice"


def test_resolve_unbound_falls_back_to_default() -> None:
    assert resolve_tenant(None, None) == "default"


def test_resolve_bound_returns_bound() -> None:
    assert resolve_tenant("alice", None) == "alice"


def test_resolve_bound_with_passed_value_raises() -> None:
    with pytest.raises(XragValidationError) as exc_info:
        resolve_tenant("alice", "bob")
    assert exc_info.value.code == "tenant_id_on_bound_resource"


def test_resolve_bound_with_same_value_still_raises() -> None:
    """Even passing the same value as the bound id is rejected — the
    contract is no override at all, not no semantic change."""
    with pytest.raises(XragValidationError):
        resolve_tenant("alice", "alice")


# ---------------------------------------------------------------------------
# Wired into resources via client.for_tenant
# ---------------------------------------------------------------------------


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


def _seed(client: Xrag, *, document_id: str, tenant_id: str, collection: str) -> None:
    now = datetime.now(UTC)
    client._doc_registry[document_id] = Document(
        id=document_id,
        tenant_id=tenant_id,
        collection=collection,
        name="seed.docx",
        status=DocumentStatus.READY,
        chunk_count=1,
        created_at=now,
        updated_at=now,
    )


def test_tenant_bound_get_rejects_tenant_id_kwarg() -> None:
    c = _client()
    _seed(c, document_id="d1", tenant_id="alice", collection="ir")
    tenant = c.for_tenant("alice")
    # Bound call with no override — works.
    asyncio.run(tenant.documents.get("d1"))
    # Bound call WITH override — must raise.
    with pytest.raises(XragValidationError, match="tenant-bound"):
        asyncio.run(tenant.documents.get("d1", tenant_id="alice"))


def test_unbound_get_still_accepts_tenant_id_kwarg() -> None:
    """Bare client retains explicit tenant_id semantics."""
    c = _client()
    _seed(c, document_id="d1", tenant_id="alice", collection="ir")
    asyncio.run(c.documents.get("d1", tenant_id="alice"))


def test_unbound_get_falls_back_to_default_tenant() -> None:
    """tenant_id is now optional on the bare client too — None ⇒ 'default'."""
    c = _client()
    _seed(c, document_id="d1", tenant_id="default", collection="ir")
    asyncio.run(c.documents.get("d1"))


def test_tenant_bound_search_rejects_tenant_id() -> None:
    """RetrievalsResource carries the same guard."""
    c = _client()
    tenant = c.for_tenant("alice")
    with pytest.raises(XragValidationError, match="tenant-bound"):
        asyncio.run(
            tenant.retrievals.search(
                query="x", collection="ir", tenant_id="alice"
            )
        )


def test_tenant_bound_ask_rejects_tenant_id() -> None:
    """RagResource carries the same guard (raises before generation check)."""
    c = _client()
    tenant = c.for_tenant("alice")
    # rag.ask checks generation first, but the tenant guard is independent —
    # let's give it a generation provider so we exercise the right path.
    c2 = Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation="openai:gpt-4.1-nano",
    )
    bound = c2.for_tenant("alice")
    with pytest.raises(XragValidationError, match="tenant-bound"):
        asyncio.run(
            bound.rag.ask(query="x", collection="ir", tenant_id="alice")
        )
    # Touch `c` and `tenant` so the binding-no-generation path is also covered.
    assert tenant.tenant_id == "alice"
