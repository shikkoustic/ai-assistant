"""
agent/state.py
--------------
Defines the shared state that flows through every node in the LangGraph.

All fields have sane defaults so nodes only need to update what they change.
"""

from __future__ import annotations
from typing import Any
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # ── Conversation memory ───────────────────────────────────────────────────
    messages: list[dict]      # [{"role": "user"|"assistant", "content": str}]

    # ── Current turn inputs ───────────────────────────────────────────────────
    user_message: str         # raw user input for this turn

    # ── Planner outputs ───────────────────────────────────────────────────────
    intent: str               # answer_question | generate_quiz | generate_flashcards
                              # | find_tutorial | general_chat
    topic: str                # extracted subject/topic from the message
    num_items: int            # num_questions / num_cards / max_results
    standalone_question: str  # the turn rewritten to stand on its own, with any
                              # pronouns/implicit context resolved from history
                              # (e.g. "teach me from scratch" → "Teach me the RAG
                              # pipeline from scratch"). Used for retrieval and
                              # web search, which need real topical signal.

    # ── Tool outputs ──────────────────────────────────────────────────────────
    tool_result: Any          # raw structured output from whatever tool ran

    # ── Final output ─────────────────────────────────────────────────────────
    final_response: str       # fully formatted string ready to print
    used_fallback: bool       # True if web search was triggered
