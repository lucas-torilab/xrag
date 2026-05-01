# Integration tests

Tests in this directory **make real network calls** — OpenAI APIs, hosted
Qdrant, Cohere reranker, etc. They are *not* run by `make unit-test` and
*not* run in CI by default. They are the right home for:

- end-to-end RAG eval smoke tests against a real config + indexed collection;
- API-shape contract checks that hit the actual OpenAI/Cohere/Qdrant SDKs;
- index-rebuild + happy-path query checks where the value is in detecting
  drift across providers.

Hermetic tests with mocks belong in `tests/unit/`.

## Markers

Every test file in this tree should mark each test (or its module) with at
least one of the markers registered in `pyproject.toml`:

```python
import pytest

pytestmark = [pytest.mark.requires_network, pytest.mark.requires_openai]

def test_my_thing(): ...
```

This lets a runner skip the test when prerequisites aren't met:

```bash
uv run pytest tests/integration -m "not requires_qdrant" -q
```

## Running

`make integration-test` runs everything under `tests/integration/`. It
expects whatever environment your tests assert on (`OPENAI_API_KEY`,
`QDRANT_URL`, etc.) to be set. Tests should `pytest.skip(...)` early when
their required env vars are missing rather than failing.

## When to write one

If you find yourself writing a unit test that:

- mocks four or more layers to avoid touching a real client, **and**
- the bug class you care about is "did the real provider's response
  shape change?",

write an integration test instead. The unit test won't catch that bug;
mocks always agree with themselves.
