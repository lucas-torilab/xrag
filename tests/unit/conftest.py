"""Shared fixtures for the hermetic unit suite.

The asymmetric-boundary contract (issue #19) makes ``Settings`` an
explicit parameter for every adapter and factory below the orchestration
boundary. Tests construct fake settings directly rather than monkey-
patching the ``get_settings`` global — this fixture is the canonical
helper for that.
"""

from __future__ import annotations

import pytest

from xrag.config.settings import Settings


@pytest.fixture
def fake_settings() -> Settings:
    """Return a defaulted ``Settings`` instance with safe placeholder credentials.

    Use this for below-boundary code paths in tests that don't care
    about specific credential values. When a test does care (e.g., the
    Qdrant per-tenant regression in
    ``test_xrag_settings_propagation.py``), construct a ``Settings(...)``
    directly with the relevant fields set instead.
    """
    return Settings(
        unstructured_api_key="test-unstructured-key",
        openai_api_key="test-openai-key",
        cohere_api_key="test-cohere-key",
        qdrant_api_key="test-qdrant-key",
    )
