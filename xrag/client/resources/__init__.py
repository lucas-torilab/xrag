"""Resource modules for the high-level :class:`xrag.client.xrag.Xrag`
client. Each resource is a thin async wrapper around the functional
API in :mod:`xrag.pipelines`.
"""

from xrag.client.resources.documents import DocumentsResource
from xrag.client.resources.rag import RagResource
from xrag.client.resources.retrievals import RetrievalsResource

__all__ = ["DocumentsResource", "RetrievalsResource", "RagResource"]
