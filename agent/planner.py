"""
agent/planner.py
----------------
Planner node: classifies the user's intent and extracts the topic using Groq
in json_mode. Falls back to keyword heuristics if the LLM call fails.

Output shape (JSON from LLM):
{
  "intent":    "answer_question" | "generate_quiz" | "generate_flashcards"
               | "find_tutorial" | "general_chat",
  "topic":     str,   // the extracted subject
  "num_items": int    // questions, cards, or video count (default 5)
}
"""

from __future__ import annotations

import json
import sys
from agent.state import AgentState
from llm.router import complete_prompt, AllModelsFailedError

VALID_INTENTS = {
    "answer_question",
    "generate_quiz",
    "generate_flashcards",
    "find_tutorial",
    "general_chat",
}

SYSTEM_PROMPT = """You are an intent classifier for an AI Study Assistant.
Classify the user's message and extract information. Return ONLY valid JSON — no prose.

Intent options:
- "answer_question"    → user wants information explained or a question answered
- "generate_quiz"      → user wants quiz/test questions generated
- "generate_flashcards"→ user wants flashcards for memorisation
- "find_tutorial"      → user wants a YouTube video or tutorial link
- "general_chat"       → greetings, thanks, meta questions, or unclear

JSON schema:
{
  "intent":    string,   // one of the five options above
  "topic":     string,   // the subject/concept being asked about; empty string for general_chat
  "num_items": integer,  // number of questions/cards/videos requested (default 5)
  "standalone_question": string  // see below
}

"standalone_question" is CRITICAL: rewrite the user's NEW MESSAGE so it stands
completely on its own, resolving any pronouns or implicit context from the
CONVERSATION HISTORY. It is used for document retrieval and web search, which
need real topical words to work.
Examples:
  history mentions RAG pipelines; new message "can u teach me from scratch"
    → "Teach the RAG pipeline from scratch, from beginner to advanced"
  history mentions photosynthesis; new message "give me 5 on that"
    → "5 quiz questions about photosynthesis"
  new message already self-contained ("what is a bloom filter")
    → repeat it as-is
Never return an empty standalone_question."""


def _keyword_fallback(message: str) -> dict:
    """Heuristic classifier used when the LLM is unavailable."""
    msg = message.lower()
    if any(w in msg for w in ["quiz", "test me", "questions on", "questions about"]):
        return {"intent": "generate_quiz", "topic": message, "num_items": 5}
    if any(w in msg for w in ["flashcard", "flash card", "memorise", "memorize"]):
        return {"intent": "generate_flashcards", "topic": message, "num_items": 8}
    if any(w in msg for w in ["video", "tutorial", "youtube", "watch", "find me"]):
        return {"intent": "find_tutorial", "topic": message, "num_items": 5}
    if any(w in msg for w in ["hi", "hello", "thanks", "thank you", "bye", "help"]):
        return {"intent": "general_chat", "topic": "", "num_items": 0}
    return {"intent": "answer_question", "topic": message, "num_items": 5}


def planner_node(state: AgentState) -> AgentState:
    """
    LangGraph node — classifies intent and extracts topic from user message.
    Uses last 3 conversation turns as context so follow-ups are understood.
    """
    user_message = state["user_message"]
    history = state.get("messages", [])

    # Build a short conversation snippet for context (last 3 exchanges = 6 msgs)
    recent = history[-6:] if len(history) > 6 else history
    history_text = "\n".join(
        f"  {m['role'].upper()}: {m['content']}" for m in recent
    ) if recent else "  (no prior conversation)"

    user_prompt = (
        f"CONVERSATION HISTORY:\n{history_text}\n\n"
        f"NEW MESSAGE: {user_message}\n\n"
        f"Classify this message and return JSON."
    )

    parsed: dict | None = None

    # ── Classify via the model router (fast tier — this is cheap extraction) ──
    try:
        raw = complete_prompt(SYSTEM_PROMPT, user_prompt, tier="fast", json_mode=True)
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
    except (AllModelsFailedError, json.JSONDecodeError, Exception) as e:
        print(f"[planner] LLM classification failed ({e}), using keyword fallback", file=sys.stderr)

    # ── Keyword heuristic final fallback ─────────────────────────────────────
    if parsed is None:
        parsed = _keyword_fallback(user_message)

    # Sanitise: ensure intent is valid
    intent = parsed.get("intent", "answer_question")
    if intent not in VALID_INTENTS:
        intent = "answer_question"

    # Use `or user_message` (not just a .get default) because the LLM may return
    # the key present-but-null, e.g. {"topic": null, "num_items": null}.
    topic = str(parsed.get("topic") or user_message).strip() or user_message

    # int(None) / int("five") would crash the whole agent turn — fall back to 5.
    try:
        num_items = int(parsed.get("num_items") or 5)
    except (TypeError, ValueError):
        num_items = 5

    # A context-free follow-up ("teach me from scratch") retrieves nothing useful,
    # so prefer the history-resolved standalone rewrite. Fall back to topic, then
    # the raw message.
    standalone = str(parsed.get("standalone_question") or "").strip()
    if not standalone:
        standalone = topic if topic and topic != user_message else user_message

    print(
        f"[planner] intent={intent!r}  topic={topic!r}  num_items={num_items}  "
        f"standalone={standalone!r}",
        file=sys.stderr,
    )

    return {
        **state,
        "intent":              intent,
        "topic":               topic,
        "num_items":           num_items,
        "standalone_question": standalone,
    }
