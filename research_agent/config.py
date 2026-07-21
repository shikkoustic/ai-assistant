"""
research_agent/config.py
------------------------
Key loading + the research pipeline's LLM entrypoint.

Historically this held a bespoke Groq-only fallback chain. It now delegates to
the project-wide multi-provider model router (llm/router.py), so the research
agents (planner/researcher/critic/analyst/writer) transparently gain the strong
free "quality" tier (OpenRouter :free models, Gemini, large Groq) with
cross-provider fallback — no changes needed at their call sites.

`groq_chat_with_fallback` is kept as a named shim (same signature) purely so
those five agents keep importing one function.
"""

import os
from datetime import date

from dotenv import load_dotenv

# Load .env from this package dir first, then any root-level/exported .env, so
# keys resolve regardless of the working directory the app/CLI is launched from.
_ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(_ENV_PATH)
load_dotenv()

# Exposed for callers (search.py needs TAVILY; agents historically imported
# GROQ_API_KEY). No hard import-time check: the router spreads calls across
# whatever providers ARE configured and degrades gracefully, and web_search
# reports a clear runtime error if TAVILY is missing — a single missing key
# must never take down the whole API process at import time.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

def current_date_context() -> str:
    """A short "today is …" preamble prepended to every research agent's prompt.

    Without it the models interpret "current", "latest" and "this year" relative
    to their training cutoff, which produces reports anchored on stale years even
    when the search results are fresh. Stating the real date — and demanding that
    every figure be attributed to a period — keeps the framing honest.
    """
    today = date.today()
    return (
        f"TODAY'S DATE IS {today:%d %B %Y} ({today:%Y-%m-%d}).\n"
        f"Interpret 'current', 'latest', 'recent', 'now' and 'this year' relative to "
        f"THIS date — not to your training data. Prefer the most recent reliable "
        f"information available, and always make clear which year or period a figure, "
        f"event, or status belongs to. If the newest information you can find predates "
        f"{today:%Y}, say so explicitly instead of presenting it as current.\n\n"
    )


from llm.router import complete


def groq_chat_with_fallback(
    messages: list[dict],
    temperature: float = 0.3,
    max_tokens: int = 4096,
    quality_first: bool = False,
) -> str:
    """Route a research-agent LLM call through the unified model router.

    quality_first=True selects the strong "quality" tier (used for prose steps:
    planner/researcher/analyst/writer) so output isn't written by a small model
    — the main cause of generic-sounding reports. quality_first=False uses the
    fast "extraction" tier (query refinement, search-angle generation).

    Raises RuntimeError if every model in the chosen tier is exhausted.
    """
    from llm.router import AllModelsFailedError
    try:
        # Research runs on the dedicated RESEARCH tiers (OpenRouter, led by Gemini
        # for reasoning) — separate from the study assistant's tiers, which stay
        # on Groq/direct-Gemini so the paid OpenRouter credits are reserved here.
        return complete(
            messages,
            tier="research_quality" if quality_first else "research_fast",
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except AllModelsFailedError as e:
        raise RuntimeError(
            f"All LLM providers were exhausted ({e}). Check that at least one of "
            f"OPENROUTER_API_KEY / GROQ_API_KEY / GEMINI_API_KEY is set, or wait "
            f"if you've hit free-tier rate limits. For a persistently too-large "
            f"prompt, try a narrower topic (fewer sub-questions)."
        ) from e
