"""
research_agent/agents/editor.py
-------------------------------
The Editor agent: a second, revision pass over the Writer's draft report.

A single-shot writer, even on a strong model, tends to leave a few sections
thin, reuse a statistic across sections, or drop/miscite a claim — because it's
generating and self-checking at the same time. Separating *revision* into its
own pass (a reflexion step) reliably lifts quality: the model now only has to
critique and fix an existing draft against the evidence, which it does far
better than getting everything right in one go.

The pass is best-effort — writer.write_report falls back to the original draft
if this returns nothing usable, so the editor can only improve a report, never
break the run.
"""

from __future__ import annotations

from research_agent.config import groq_chat_with_fallback, current_date_context

_SYSTEM_PROMPT = """\
You are a meticulous senior research editor. You receive a DRAFT research report \
and the EVIDENCE it must be grounded in — a numbered SOURCE LIST plus the \
researched claims, key data points, nuances, and cross-cutting analysis. Your job \
is to return a REVISED, sharper, more credible version of that report.

First, silently run this SELF-REVIEW of the draft:
- COVERAGE: is every researched sub-question actually ANSWERED by a section, or does \
  a section drift off its question / leave it half-addressed? Every sub-question in \
  the evidence must be covered.
- INTERNAL CONSISTENCY: do any two numbers, dates, or claims in the report CONTRADICT \
  each other without explanation? Reconcile them, or explicitly note the discrepancy.
- SHALLOW SECTIONS that under-use the available claims and data points — the most \
  common flaw. A section that states two facts when the evidence offers six is \
  under-written.
- CITATIONS: factual sentences missing a [n] marker, or citing the wrong source \
  number.
- UNSUPPORTED CONTENT: any claim, statistic, date, or named entity NOT present in \
  the evidence — delete it or hedge it explicitly.
- EPISTEMIC CLARITY: are established facts, interpretations, and forward-looking \
  projections/predictions clearly distinguished (not stated with equal certainty)?
- REPETITION / PADDING: the same fact, number, or sentence reused across the \
  summary, a body section, the insights, and the conclusion.
- GENERIC FILLER that "any chatbot could write" instead of source-grounded \
  specifics; vague headings; a summary that just repeats section 1.

Then output ONLY the fully revised report in Markdown, fixing every issue found:
- DEEPEN thin sections using the SPECIFIC claims, data points, and nuances in the \
  evidence — weave in the concrete numbers, dates, and named entities explicitly.
- Every factual sentence ends with the correct [n] citation(s) drawn ONLY from the \
  provided SOURCE LIST numbering. Never invent a source or a number.
- Make every section cover DISTINCT ground; cut repeated facts. The Executive \
  Summary stays higher-level than the body; "Key Insights & Analysis" contains \
  only genuine cross-cutting synthesis; the Conclusion is a short forward-looking \
  wrap-up, not a re-listing.
- KEEP THE REPORT WITHIN 1100-1700 WORDS. Deepening a thin section means adding \
  specifics, not length — offset it by cutting padding elsewhere. If the draft \
  is over budget, your job includes tightening it.
- PRESERVE the section order and headings structure, and preserve verbatim any \
  line that begins "> ⚠️ Note: This section could not be fully verified …".
- Do NOT add a "## Sources" section — it is appended automatically. End after the \
  Conclusion.

Return the complete revised report and NOTHING else — no preamble, no notes on \
what you changed, no code fences.
"""


def revise_report(topic: str, draft: str, evidence_context: str, source_list: str) -> str:
    """
    Revise *draft* into a deeper, tighter, better-cited report.

    Args:
        topic:            The research topic.
        draft:            The Writer agent's first-pass report (Markdown).
        evidence_context: The formatted researched sub-questions + analysis the
                          report must stay grounded in.
        source_list:      The canonical numbered "[n] url" list (the only valid
                          citation numbers).

    Returns:
        The revised report Markdown. Raises on total LLM failure (the caller
        treats any failure/too-short result as "keep the draft").
    """
    user_message = (
        f"{current_date_context()}"
        f"Research Topic: {topic}\n\n"
        f"=== SOURCE LIST (the ONLY valid citation numbers) ===\n"
        f"{source_list or '(no sources)'}\n\n"
        f"=== EVIDENCE the report must reflect (claims, data points, nuances, analysis) ===\n"
        f"{evidence_context}\n\n"
        f"=== DRAFT REPORT TO REVISE ===\n"
        f"{draft}"
    )
    return groq_chat_with_fallback(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=4500,
        quality_first=True,
    )
