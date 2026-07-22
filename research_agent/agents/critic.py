import json
import re
import sys
from research_agent.config import groq_chat_with_fallback
from research_agent.json_utils import extract_json

_SYSTEM_PROMPT = """\
You are a rigorous fact-checking critic reviewing AI-generated research.

You will be given:
- A sub-question that was being researched
- A research summary containing a paragraph-level summary and a list of claims, \
  each attributed to one or more source URLs

GUIDING PRINCIPLE: Your job is to catch research that is genuinely weak — NOT to
demand perfection. Web research on a free tier will rarely have two independent
sources for every single claim, and that is fine. Approve research that is solid
and useful overall, even if a few individual claims are single-sourced. Be a
quality gate, not an impossible bar — endless retries waste time and rarely
improve good research.

Evaluate against these criteria:

1. RELEVANCE: Does the research actually answer the sub-question? This matters
   most. Off-topic, vague, or empty research should be sent back.

2. DEPTH & SUBSTANCE: Does it contain real substance — several concrete claims
   AND some data points (numbers, statistics, dates, magnitudes)? Send back only
   if it is a generic skim with essentially no specifics.

3. SOURCE COVERAGE: Is the research drawn from credible sources? Flag ONLY when a
   central, contested, or surprising claim rests on a single weak source. Do NOT
   flag well-established facts or minor supporting claims for being single-sourced.

4. CONTRADICTIONS: Do claims from different sources contradict each other? If so,
   note it explicitly (this is a genuine reason to send back).

5. OVERALL VERDICT — apply this DECISION RULE strictly and mechanically:

   Return "APPROVED" if ALL of these hold:
     (a) the research is on-topic and addresses the sub-question,
     (b) it has at least 3 relevant claims,
     (c) it has at least 2 concrete data points (numbers/dates/statistics),
     (d) it cites at least 2 distinct source URLs across all claims combined,
     (e) there is no unresolved direct contradiction between sources.
   If all five hold, you MUST return APPROVED — even if some specific figures
   rest on a single source, and even if the research is not exhaustive. Do NOT
   withhold approval merely because more sources or detail could theoretically
   be added. When genuinely on the fence, APPROVE.

   Return "NEEDS_MORE_RESEARCH" ONLY if one or more of (a)-(e) fails — i.e. the
   research is off-topic, nearly empty, has almost no concrete data, rests
   entirely on a single source, or contains an unresolved contradiction. In that
   case give precise, actionable follow-up instructions.

Respond ONLY with valid JSON. No markdown, no code fences, no extra text.

Required format:
{
  "verdict": "APPROVED" or "NEEDS_MORE_RESEARCH",
  "reasoning": "Brief explanation of the verdict (2-4 sentences).",
  "specific_feedback": "If NEEDS_MORE_RESEARCH: precise instructions for what the \
Research Agent should search for next (e.g., 'Find a second independent source for \
the claim about X — current source is Y. Also verify claim Z which appears \
unsupported.'). If APPROVED, set this to null."
}
"""


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ``` or ``` ... ```) if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _format_research_for_critic(subquestion: str, research_summary: dict) -> str:
    """Format the sub-question and research summary into a clear prompt payload."""
    lines = []
    lines.append(f"Sub-question: {subquestion}")
    lines.append("")
    lines.append(f"Summary: {research_summary.get('summary', 'N/A')}")
    lines.append("")
    lines.append("Claims:")

    for i, claim_obj in enumerate(research_summary.get("claims", []), start=1):
        claim_text = claim_obj.get("claim", "")
        sources = claim_obj.get("sources", [])
        confidence = claim_obj.get("confidence", "n/a")
        source_str = ", ".join(sources) if sources else "no sources listed"
        lines.append(f"  [{i}] ({confidence} confidence) {claim_text}")
        lines.append(f"       Sources: {source_str}")

    data_points = research_summary.get("key_data_points", [])
    lines.append("")
    lines.append(f"Key data points ({len(data_points)}):")
    if data_points:
        for dp in data_points:
            lines.append(f"  - {dp}")
    else:
        lines.append("  (none — the research may lack concrete data)")

    nuances = research_summary.get("nuances", [])
    if nuances:
        lines.append("")
        lines.append("Noted nuances / caveats:")
        for n in nuances:
            lines.append(f"  - {n}")

    return "\n".join(lines)


def critique_research(subquestion: str, research_summary: dict) -> dict:
    """
    Evaluate the quality of research for a given sub-question.

    Args:
        subquestion:       The original sub-question being researched.
        research_summary:  Dict produced by the Research Agent, shaped like:
                           {"summary": str, "claims": [{"claim": str, "sources": [str]}]}

    Returns:
        A dict shaped like:
        {
            "verdict":           "APPROVED" | "NEEDS_MORE_RESEARCH",
            "reasoning":         str,
            "specific_feedback": str | None,
        }

    Raises:
        ValueError: if the LLM response cannot be parsed as valid JSON.
    """
    user_message = _format_research_for_critic(subquestion, research_summary)

    try:
        raw = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
        )
    except Exception as e:
        print(f"[critic.py] ERROR calling Groq API: {e}", file=sys.stderr)
        raise

    try:
        result = extract_json(raw)
    except ValueError as e:
        print(
            f"[critic.py] Failed to parse LLM response as JSON.\nRaw response:\n{raw}",
            file=sys.stderr,
        )
        raise ValueError(f"Critic returned invalid JSON: {e}") from e

    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object from critic, got: {type(result)}")

    # Normalise: ensure both keys are present
    result.setdefault("reasoning", "")
    result.setdefault("specific_feedback", None)

    return result
