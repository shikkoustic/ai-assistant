import json
import re
import sys
from research_agent.config import groq_chat_with_fallback, current_date_context
from research_agent.json_utils import extract_json

_SYSTEM_PROMPT = """\
You are a senior research strategist. Your job is to break a broad research \
topic into 5 to 6 specific, independently researchable sub-questions that \
TOGETHER produce a genuinely in-depth report — not a shallow overview any \
chatbot could generate off the top of its head.

Stay tightly anchored to what the user actually asked. If the topic names a \
specific year, place, event, or angle, EVERY sub-question must be about THAT \
specific thing — do not drift into generic background (e.g. for "why is 2026 \
hot", ask about 2026's specific drivers and forecasts, NOT generic "what is \
climate change"). Specificity to the user's exact question is essential.

Think about angle coverage. A strong decomposition deliberately spans several \
of these dimensions rather than asking four variations of the same factual \
question:
  - FACTS & CURRENT STATE — what is actually true / happening right now.
  - DATA & NUMBERS — concrete statistics, market sizes, growth rates, dates, \
    magnitudes. Frame at least one sub-question so it demands quantitative answers.
  - DRIVERS & MECHANISMS — why it is happening; causes and how things work.
  - STAKEHOLDERS & PERSPECTIVES — who is affected, who disagrees, competing views.
  - RISKS, CHALLENGES & CRITICISMS — what could go wrong, open problems, counterarguments.
  - TRENDS & FUTURE OUTLOOK — where it is heading, forecasts, what is changing.

Rules:
- Each sub-question must be self-contained and answerable through web research alone.
- Each must be specific enough to yield concrete, sourced facts — avoid vague, \
  abstract, or philosophical phrasing.
- Avoid overlap: each sub-question should open a distinct line of inquiry.
- Collectively they must cover the topic with real depth, spanning at least \
  four of the dimensions above.
- Respond ONLY with a valid JSON array. Do not include any explanation, markdown, \
  code fences, or extra text.

Required format:
[
  {"id": 1, "question": "..."},
  {"id": 2, "question": "..."},
  {"id": 3, "question": "..."},
  {"id": 4, "question": "..."}
]
"""


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ``` or ``` ... ```) if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def plan_research(topic: str) -> list[dict]:
    """
    Call the Groq LLM to decompose a research topic into 3-5 sub-questions.

    Returns:
        A list of dicts shaped like: [{"id": int, "question": str}, ...]

    Raises:
        ValueError: if the LLM response cannot be parsed as valid JSON.
    """
    user_message = f"{current_date_context()}Research topic: {topic}"

    try:
        raw = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            quality_first=True,
        )
    except Exception as e:
        print(f"[planner.py] ERROR calling Groq API: {e}", file=sys.stderr)
        raise

    try:
        subquestions = extract_json(raw)
    except ValueError as e:
        print(f"[planner.py] Failed to parse LLM response as JSON.\nRaw response:\n{raw}", file=sys.stderr)
        raise ValueError(f"Planner returned invalid JSON: {e}") from e

    if not isinstance(subquestions, list):
        raise ValueError(f"Expected a JSON array from planner, got: {type(subquestions)}")

    return subquestions
