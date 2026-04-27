"""Tenant-bound view of an :class:`xrag.client.base.Xrag` client.

Returned by ``Xrag.for_tenant(tenant_id)``. Methods on this proxy are
identical to those on the bare resources but do not accept a
``tenant_id`` parameter — the bound tenant is used for every call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xrag.client.base import Xrag
    from xrag.client.resources.documents import DocumentsResource
    from xrag.client.resources.rag import RagResource
    from xrag.client.resources.retrievals import RetrievalsResource


class XragTenant:
    """A thin proxy that pre-binds ``tenant_id`` on every resource call."""

    def __init__(self, client: Xrag, tenant_id: str) -> None:
        self._client = client
        self._tenant_id = tenant_id

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def documents(self) -> DocumentsResource:
        from xrag.client.resources.documents import DocumentsResource as _R

        return _R(self._client, bound_tenant=self._tenant_id)

    @property
    def retrievals(self) -> RetrievalsResource:
        from xrag.client.resources.retrievals import RetrievalsResource as _R

        return _R(self._client, bound_tenant=self._tenant_id)

    @property
    def rag(self) -> RagResource:
        from xrag.client.resources.rag import RagResource as _R

        return _R(self._client, bound_tenant=self._tenant_id)
