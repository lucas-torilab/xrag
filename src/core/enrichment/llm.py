from __future__ import annotations

import re

from langchain_openai import ChatOpenAI

from src.config.settings import get_settings

_KEYWORD_PROMPT_TEMPLATE = """## Role
You are a text analyzer.

## Task
Extract the most important keywords/phrases of a given piece of text content.

## Requirements
- Summarize the text content, and give the top {topn} important keywords/phrases.
- The keywords MUST be in the same language as the given piece of text content.
- The keywords are delimited by ENGLISH COMMA.
- Output keywords ONLY.

---

## Text Content
{content}
"""

_QUESTION_PROMPT_TEMPLATE = """## Role
You are a text analyzer.

## Task
Propose {topn} questions about a given piece of text content.

## Requirements
- Understand and summarize the text content, and propose the top {topn} important questions.
- The questions SHOULD NOT have overlapping meanings.
- The questions SHOULD cover the main content of the text as much as possible.
- The questions MUST be in the same language as the given piece of text content.
- One question per line.
- Output questions ONLY.

---

## Text Content
{content}
"""


class OpenAIEnrichmentClient:
    """Minimal OpenAI client for RAGFlow-style chunk enrichment prompts."""

    def __init__(self, model: str, temperature: float = 0.2) -> None:
        settings = get_settings()
        self._client = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=settings.openai_api_key,
        )

    def keyword_extraction(self, content: str, topn: int) -> str:
        """Extract keywords using the RAGFlow keyword prompt."""
        prompt = _KEYWORD_PROMPT_TEMPLATE.format(content=content, topn=topn)
        return self._invoke(prompt)

    def question_proposal(self, content: str, topn: int) -> str:
        """Generate questions using the RAGFlow question prompt."""
        prompt = _QUESTION_PROMPT_TEMPLATE.format(content=content, topn=topn)
        return self._invoke(prompt)

    def _invoke(self, prompt: str) -> str:
        """Run a single text-only prompt and normalize the response."""
        response = self._client.invoke(
            [
                ("system", prompt),
                ("human", "Output: "),
            ]
        )
        content = response.content if isinstance(response.content, str) else ""
        content = re.sub(r"^.*</think>", "", content, flags=re.DOTALL).strip()
        if "**ERROR**" in content:
            return ""
        return content
