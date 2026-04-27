"""High-level v0.2 ``Xrag`` async client.

Composable, opt-in surface — see ``docs/sub-plans/xrag-public-api.md``.
The functional API in :mod:`xrag.pipelines` (``run_ingest``, ``run_rag``)
remains the power-user escape hatch and is what the resources delegate
to under the hood.
"""

from xrag.client.tenant import XragTenant
from xrag.client.xrag import Xrag

__all__ = ["Xrag", "XragTenant"]
