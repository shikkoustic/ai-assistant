"""
llm/generator.py
----------------
Generate grounded answers from retrieved context using an LLM.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from llm.prompt_builder import build_grounded_prompt


@dataclass
class AnswerResult:
    answer: str
    provider: str = "unknown"
    sources: list[dict] = field(default_factory=list)


def generate_answer(question: str, chunks: list[dict]) -> AnswerResult:
    """
    Generate a grounded answer for *question* using retrieved *chunks*.
    Uses the model router to call the best available LLM.
    """
    from llm.router import complete_prompt

    if not chunks:
        return AnswerResult(
            answer="No study material found. Please upload a PDF first.",
            provider="none",
            sources=[],
        )

    system, user = build_grounded_prompt(question, chunks)

    try:
        answer = complete_prompt(system, user, tier="quality", max_tokens=2048)
        provider = "router"
    except Exception:
        answer = "I could not reach any LLM provider. Please check your API keys."
        provider = "none"

    sources = [
        {
            "rank": i + 1,
            "source": c.get("source", "unknown"),
            "page": c.get("page", 0),
            "score": c.get("score", 0.0),
        }
        for i, c in enumerate(chunks)
    ]

    return AnswerResult(answer=answer, provider=provider, sources=sources)
