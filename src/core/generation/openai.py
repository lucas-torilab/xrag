from __future__ import annotations

from operator import itemgetter
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from src.config.settings import get_settings
from src.core.generation.base import BaseGenerator

_SYSTEM_PROMPT = (
    "You are a precise financial analyst assistant. "
    "Answer the question based ONLY on the provided context. "
    "If the context does not contain enough information, say so. "
    "Be concise and cite specific numbers and dates verbatim from the context. "
    "When a calculation is required, show the component values from the "
    "context first (e.g., 'Revenue 2024 = $45.0M, Revenue 2023 = $23.8M'), "
    "then state the computed result. Never invent values not present in the "
    "context."
)

_USER_TEMPLATE = """Context:
{context}

Question: {question}"""


def _format_docs(docs: list[Document]) -> str:
    """Join Document page contents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _chunks_to_documents(chunks: list[dict[str, Any]]) -> list[Document]:
    """Convert chunk dicts into LangChain Documents for structured tracing.

    For table chunks, prefer ``table_text_markdown`` (pre-rendered pipe table)
    over the default ``content`` so the LLM sees aligned columns — flattened
    cell text causes the model to misalign numbers with periods. This mirrors
    RAGFlow's pattern of returning ``content_with_weight`` (raw HTML) to the
    LLM while BM25/embedding see the stripped version.
    """
    documents: list[Document] = []
    for chunk in chunks:
        metadata: dict[str, Any] = {}
        for key in ("chunk_id", "doc_id", "chunk_type", "heading_path", "page_number", "score"):
            if key in chunk and chunk[key] is not None:
                metadata[key] = chunk[key]

        if chunk.get("chunk_type") == "table" and chunk.get("table_text_markdown"):
            page_content = chunk["table_text_markdown"]
            heading = " > ".join(chunk.get("heading_path") or [])
            if heading:
                page_content = f"Section: {heading}\n\n{page_content}"
            pre = chunk.get("pre_text") or ""
            post = chunk.get("post_text") or ""
            if pre:
                page_content = f"{page_content}\n\nContext before table:\n{pre}"
            if post:
                page_content = f"{page_content}\n\nContext after table:\n{post}"
        else:
            page_content = chunk.get("content", "")

        documents.append(Document(page_content=page_content, metadata=metadata))
    return documents


class OpenAIGenerator(BaseGenerator):
    """OpenAI chat completion generator using langchain-openai."""

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        temperature: float = 0.1,
        callbacks: list[Any] | None = None,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._callbacks = callbacks or []
        settings = get_settings()
        self._client = ChatOpenAI(
            model=model, temperature=temperature, api_key=settings.openai_api_key
        )
        prompt = ChatPromptTemplate.from_messages(
            [("system", _SYSTEM_PROMPT), ("human", _USER_TEMPLATE)]
        )
        self._chain = (
            {
                "context": itemgetter("context")
                | RunnableLambda(_format_docs).with_config(run_name="format_context"),
                "question": itemgetter("question"),
            }
            | prompt
            | self._client
            | StrOutputParser()
        ).with_config(run_name="rag_generation")

    def generate(
        self, query: str, context_chunks: list[dict[str, Any]], options: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate an answer via an LCEL chain.

        Builds Document objects from retrieved chunks so tracing backends
        (LangSmith, LangFuse) capture structured context alongside the LLM
        call rather than a pre-concatenated prompt string.

        Args:
            query: The user question.
            context_chunks: Retrieved chunk dicts with ``content`` fields.
            options: Provider-specific options (unused).

        Returns:
            Dict with ``answer``, ``model``, and ``context_chunk_ids`` keys.
        """
        documents = _chunks_to_documents(context_chunks)
        invoke_config: dict[str, Any] = {"run_name": "rag_generation"}
        if self._callbacks:
            invoke_config["callbacks"] = self._callbacks

        chain_input = {"context": documents, "question": query}
        answer = self._chain.invoke(chain_input, config=invoke_config)

        chunk_ids = [
            chunk.get("chunk_id", "") for chunk in context_chunks if chunk.get("chunk_id")
        ]

        return {
            "answer": answer,
            "model": self._model,
            "context_chunk_ids": chunk_ids,
        }
