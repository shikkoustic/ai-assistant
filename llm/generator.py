"""
llm/generator.py
----------------
Orchestrates the full RAG answer pipeline:

  retrieved chunks  →  prompt_builder  →  Groq (primary)
                                               ↓ (if unavailable)
                                           Gemini (fallback)
                                               ↓
                                        AnswerResult (answer + sources)

The caller (main.py) only needs to call generate_answer() and get back
a clean result object — it never touches the LLM clients directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm.prompt_builder  import build_prompt
from llm.router          import complete_prompt, AllModelsFailedError


@dataclass
class AnswerResult:
    """Returned by generate_answer() — answer text + grounding metadata."""
    answer:   str
    provider: str          # "router" (multi-provider) or "none"
    sources:  list[dict] = field(default_factory=list)
    # sources entries: {rank, source, page, chunk_id, score}


def generate_answer(question: str, chunks: list[dict]) -> AnswerResult:
    """
    Full RAG pipeline: build prompt → call LLM → return answer + sources.

    Tries Groq first; falls back to Gemini if Groq is unavailable.
    Raises RuntimeError only if both providers fail.

    Args:
        question: The user's question string.
        chunks:   Top-k retrieved chunks from retrieval.query.retrieve().

    Returns:
        AnswerResult with the grounded answer and source metadata.
    """
    # NOTE: an empty `chunks` is NOT a dead end. A study assistant that refuses to
    # answer anything the user hasn't uploaded notes for is useless, so we still
    # build the prompt (with an explicit "no material retrieved — teach it" context)
    # and let the model teach from general knowledge.
    system_prompt, user_message = build_prompt(question, chunks)

    # Grounded answers are user-facing synthesis → the strong "quality" tier.
    # The router spreads the call across every configured free provider
    # (OpenRouter :free / Gemini / Groq) and only raises if all are exhausted.
    try:
        # A "teach me X properly" answer is a full lesson (headings, tables, code),
        # which comfortably exceeds the 2048-token default and would otherwise get
        # truncated mid-code-block. Give it room.
        answer = complete_prompt(
            system_prompt, user_message, tier="quality", max_tokens=6000,
        )
        provider = "router"
    except AllModelsFailedError as err:
        raise RuntimeError(
            f"All LLM providers failed ({err}).\n"
            f"Set at least one of OPENROUTER_API_KEY / GROQ_API_KEY / "
            f"GEMINI_API_KEY in your .env file."
        ) from err

    # ── Build source list for display ─────────────────────────────────────────
    sources = [
        {
            "rank":     c["rank"],
            "source":   c["source"],
            "page":     c["page"],
            "chunk_id": c["chunk_id"],
            "score":    c["score"],
        }
        for c in chunks
    ]

    return AnswerResult(answer=answer, provider=provider, sources=sources)
