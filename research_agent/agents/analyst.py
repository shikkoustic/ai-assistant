"""
analyst.py — Cross-cutting synthesis agent.

Where the Research Agent works one sub-question at a time, the Analyst reads
 ALL verified findings together and does the thing a single-shot LLM cannot:
connect findings across sub-questions, surface tensions and patterns, and draw
out second-order implications. Its output is what turns a stitched-together set
of summaries into a report with genuine insight.

Runs once, after the research/critic loop and before the Writer.
"""

import json
import re
import sys
from research_agent.config import groq_chat_with_fallback, current_date_context
from research_agent.json_utils import extract_json

_SYSTEM_PROMPT = """\
You are a senior research analyst. You are given a topic and the verified \
findings for every sub-question (summaries, claims, data points, nuances). Your \
job is to produce SYNTHESIS the reader could NOT get by reading the findings \
separately. This is the highest-value part of the report, so it must earn its \
place — never restate.

ABSOLUTE RULE — NO RESTATEMENT: Do not repeat, paraphrase, or summarise what a \
single sub-question already says. If an "insight" would still be true and \
sensible after reading only ONE sub-question, it is NOT an insight — delete it. \
Every key insight MUST connect information from TWO OR MORE different \
sub-questions, or reveal a pattern/consequence not visible in any single one.

Illustrative shapes ONLY (do not copy these words or numbers — they are generic
placeholders, NOT facts about your topic):
  WEAK (banned, just restates one sub-question): "Metric A rose by the reported
    amount and Agency B launched a program."
  STRONG (connects sub-questions): "The same driver that sub-question 2 identifies
    as causing effect X is what sub-question 3 shows scaling up cost Y — yet the
    response documented in sub-question 4 covers only a fraction of it, so the gap
    between threat and mitigation is the real story."
Use ONLY the specific numbers, names, and facts that appear in the findings below.
Never import a figure or entity that is not present in this run's findings.

Produce four things:

1. KEY INSIGHTS — 4-6 non-obvious takeaways, each explicitly connecting 2+ \
   sub-questions or revealing an emergent pattern. State the connection, not the \
   facts alone.

2. TENSIONS & CONTRADICTIONS — where findings pull against each other, sources \
   disagree, or the data complicates the obvious narrative. Empty list if truly \
   none — never invent.

3. IMPLICATIONS — the "so what": second-order consequences and what likely \
   follows, that go BEYOND what any sub-question states. Aim for 3-5.

4. OPEN QUESTIONS — important things the research did NOT resolve: gaps, \
   unknowns, thin-evidence areas.

Rules:
- Ground everything in the provided findings; introduce no new external facts.
- Every item must be specific to THIS topic — reject anything that would be true \
  of any research report.
- Respond ONLY with valid JSON. No markdown, no code fences, no extra text.

Required format:
{
  "key_insights": ["Insight grounded in the findings...", "..."],
  "tensions": ["A place where findings conflict...", "..."],
  "implications": ["A second-order consequence...", "..."],
  "open_questions": ["Something the research did not resolve...", "..."]
}
"""


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ``` or ``` ... ```) if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _format_findings(subquestions: list[dict]) -> str:
    """Render all researched sub-questions into a compact block for the analyst."""
    lines = []
    for sq in subquestions:
        verified = "verified" if sq.get("verified") else "unverified"
        lines.append(f"--- Sub-question {sq['id']} [{verified}] ---")
        lines.append(f"Q: {sq['question']}")
        lines.append(f"Summary: {sq.get('research_summary') or 'N/A'}")

        claims = sq.get("claims", [])
        if claims:
            lines.append("Claims:")
            for c in claims:
                conf = c.get("confidence", "")
                conf_str = f" ({conf})" if conf else ""
                lines.append(f"  - {c.get('claim', '')}{conf_str}")

        data_points = sq.get("key_data_points", [])
        if data_points:
            lines.append("Data points:")
            for dp in data_points:
                lines.append(f"  - {dp}")

        nuances = sq.get("nuances", [])
        if nuances:
            lines.append("Nuances:")
            for n in nuances:
                lines.append(f"  - {n}")

        lines.append("")
    return "\n".join(lines)


def analyse_findings(topic: str, subquestions: list[dict]) -> dict:
    """
    Synthesise across all researched sub-questions to produce cross-cutting
    insights, tensions, implications, and open questions.

    Returns a dict:
        {
            "key_insights":   [str, ...],
            "tensions":       [str, ...],
            "implications":   [str, ...],
            "open_questions": [str, ...],
        }

    On any failure, returns a dict of empty lists so the pipeline can still
    produce a report (the Writer simply omits the analysis section).
    """
    _EMPTY = {"key_insights": [], "tensions": [], "implications": [], "open_questions": []}
    _KEYS = ("key_insights", "tensions", "implications", "open_questions")

    researched = [sq for sq in subquestions if sq.get("research_summary")]
    if not researched:
        return dict(_EMPTY)

    user_message = (
        f"{current_date_context()}"
        f"Research Topic: {topic}\n\n"
        f"Verified Findings:\n\n{_format_findings(researched)}"
    )
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    # The "Key Insights & Analysis" section is the report's most valuable part, so
    # a flaky model call or a one-off parse failure shouldn't silently leave it
    # empty. Retry a couple of times; only give up (empty) if every attempt
    # fails or genuinely yields nothing.
    for attempt in range(1, 3):
        try:
            raw = groq_chat_with_fallback(
                messages=messages, temperature=0.4, max_tokens=2048, quality_first=True,
            )
            result = extract_json(raw)
        except Exception as e:  # noqa: BLE001 — LLM or JSON failure; retry then degrade
            print(f"[analyst.py] attempt {attempt}/2 failed: {e}", file=sys.stderr)
            continue

        # Models sometimes return a bare JSON array instead of the object — either
        # a list containing the object, or just the insights themselves. Coerce
        # rather than discarding a perfectly good analysis.
        if isinstance(result, list):
            obj = next((x for x in result if isinstance(x, dict) and
                        any(k in x for k in _KEYS)), None)
            if obj is not None:
                result = obj
            elif all(isinstance(x, str) for x in result) and result:
                result = {"key_insights": result}

        if not isinstance(result, dict):
            print(f"[analyst.py] attempt {attempt}/2: expected object, got {type(result)}",
                  file=sys.stderr)
            continue

        for key in _KEYS:
            if not isinstance(result.get(key), list):
                result[key] = []

        # Accept as soon as we get *some* content; on the final attempt accept
        # even an all-empty result (the topic may genuinely have no cross-cutting
        # tensions/insights) rather than looping forever.
        if any(result[key] for key in _KEYS) or attempt == 2:
            return result

    return dict(_EMPTY)
