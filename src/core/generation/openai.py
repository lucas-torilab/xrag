from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from src.core.generation.base import BaseGenerator

_SYSTEM_PROMPT = (
    "You are a precise financial analyst assistant. "
    "Answer the question based ONLY on the provided context. "
    "If the context does not contain enough information, say so. "
    "Be concise and cite specific numbers when available."
)

_USER_TEMPLATE = """Context:
{context}

Question: {question}"""


class OpenAIGenerator(BaseGenerator):
    """OpenAI chat completion generator using langchain-openai."""

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        temperature: float = 0.1,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._client = ChatOpenAI(model=model, temperature=temperature)

    def generate(
        self, query: str, context_chunks: list[dict[str, Any]], options: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate an answer via OpenAI chat completion.

        Args:
            query: The user question.
            context_chunks: Retrieved chunk dicts with ``content`` fields.
            options: Provider-specific options (unused).

        Returns:
            Dict with ``answer``, ``model``, and ``context_chunk_ids`` keys.
        """
        context = "\n\n---\n\n".join(
            chunk.get("content", "") for chunk in context_chunks
        )
        prompt = _USER_TEMPLATE.format(context=context, question=query)

        messages = [
            ("system", _SYSTEM_PROMPT),
            ("human", prompt),
        ]
        response = self._client.invoke(messages)

        chunk_ids = [
            chunk.get("chunk_id", "") for chunk in context_chunks if chunk.get("chunk_id")
        ]

        return {
            "answer": response.content,
            "model": self._model,
            "context_chunk_ids": chunk_ids,
        }
