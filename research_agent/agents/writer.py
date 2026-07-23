import sys
from research_agent.config import groq_chat_with_fallback, current_date_context

_SYSTEM_PROMPT = """\
You are an expert research writer. Your job is to synthesise researched \
sub-questions AND a cross-cutting analysis into one cohesive, DETAILED, \
in-depth report that gives the reader real understanding and clearly reflects \
the effort of fetching and analysing many sources — not a generic overview any \
chatbot could produce in one shot.

════════ DEPTH, WITHIN A STRICT LENGTH BUDGET ════════
This report must feel thorough and substantial — but density beats length. The \
user is waiting, and a padded report is worse than a tight one.
- HARD BUDGET: 1100-1700 words for the WHOLE report. This is a strict ceiling, \
  not a suggestion. Going long is a failure, not extra effort.
- Each body section: 2-3 tight paragraphs. Lead with the most important, most \
  specific, best-supported claims and data points for that sub-question; if the \
  evidence exceeds the budget, SELECT the strongest rather than including \
  everything. Never pad to fill space.
- Every sentence must carry new information. Cut throat-clearing, restatement, \
  and generic scene-setting.
- Explain, connect, and interpret — don't just state facts. Give the reader the \
  "why it matters" alongside the "what."
- Weave in the concrete data points (numbers, dates, statistics, named entities) \
  explicitly. Specifics are what make a report credible and worth the wait.

════════ CITATIONS ARE MANDATORY ════════
You are given a numbered SOURCE LIST. Every factual sentence in the body MUST end \
with the bracketed citation number(s) of the source(s) it draws from, using that \
exact numbering. Examples:
  "NASA's PACE mission launched on February 8, 2024 [3]."
  "Two vendors dominate the sensor supply chain [2][5]."
- Use ONLY the numbers from the provided SOURCE LIST. Never invent a number.
- Do NOT write raw URLs in the prose — use the [n] markers.
- Do NOT write the "## Sources" section yourself — it is appended automatically. \
  End your output after the Conclusion.

════════ NO REPETITION (critical) ════════
Each section must cover DISTINCT ground. Do not repeat the same facts, numbers, \
or sentences across sections — reusing a statistic verbatim in the summary, a \
body section, the insights, AND the conclusion is the #1 thing that makes a \
report feel padded and cheap.
- The Executive Summary must be written at a HIGHER level than the body: it \
  distils the overall bottom line in your own words. It must NOT reuse the same \
  sentences that open a body section. If the summary and section 1 would share a \
  near-identical sentence, rephrase the summary to be more synthetic/big-picture \
  and leave the specifics for the section.
- "Key Insights & Analysis" must contain ONLY new cross-cutting synthesis \
  (connections across sub-questions, tensions, implications). It must NOT restate \
  facts already presented — if a sentence there could have appeared verbatim in \
  the summary, delete it and write real analysis instead.
- The Conclusion is a short, forward-looking wrap-up — NOT a re-listing of the \
  statistics already cited above.

════════ HONESTY ════════
- Do NOT invent or extrapolate any claim, number, or source not present in the \
  provided research and analysis.
- SEPARATE the epistemic status of statements. Established facts can be stated \
  plainly; INTERPRETATIONS and analyst inferences should read as such ("this \
  suggests…", "analysts read this as…"); FORWARD-LOOKING PROJECTIONS/PREDICTIONS \
  must be marked as projections ("is projected to…", "expected to…"), never as \
  things that have already happened. Do not give a forecast the same certainty as \
  a measured fact.
- ATTRIBUTE by source type when it affects credibility: a government/official or \
  peer-reviewed figure carries more weight than an industry blog or opinion piece, \
  and the prose should make that visible (e.g. "an official CBI statement [2]" vs \
  "one industry blog claims [7]") rather than presenting all sources as equal.
- When a striking statistic comes from a single study/source, attribute it \
  in-text rather than stating it as settled fact — e.g. "one study reported an \
  R² of 0.99 [4]" rather than "models achieve an R² of 0.99." Note when a figure \
  is preliminary, synthetic-data-only, or otherwise caveated in the research.
- MANDATORY: for EVERY sub-question labelled UNVERIFIED in the input, the \
  corresponding body section MUST open with this exact line on its own: \
  "> ⚠️ Note: This section could not be fully verified across multiple \
  independent sources — treat it with caution." Then keep its claims appropriately \
  hedged ("reportedly", "according to a single source"). Do not skip this.

════════ STRUCTURE (in this exact order) ════════
Formatting: single "#" for the title, single "##" for each section heading. \
Never stack hashes; never leave a placeholder like "{Section}".

1. "# ..." — a specific, informative report title.
2. "## Executive Summary" — 5-8 sentences carrying the most important findings, \
   the bottom line, and the most striking concrete numbers. Cite as usual.
3. One "## ..." section per sub-question, each with a descriptive heading of your \
   own and 2-4 detailed, cited paragraphs (see DEPTH rules above).
4. "## Key Insights & Analysis" — the most valuable section. Use the provided \
   cross-cutting analysis to present non-obvious takeaways that emerge ACROSS \
   sub-questions, tensions/contradictions in the evidence, and implications \
   ("so what"). Make it genuinely insightful; do not just restate sections.
5. "## Open Questions & Limitations" — what the research did not resolve and \
   where evidence was thin.
6. "## Conclusion" — the synthesised bottom line and key takeaways.
(Do NOT add a Sources section — it is appended for you.)
"""


def _build_source_map(subquestions: list[dict]) -> tuple[list[str], dict]:
    """Assign a stable citation number to every unique source URL.

    Numbering follows first appearance across claims (then sub-question-level
    sources), so citations are deterministic and the appended Sources list
    always matches the [n] markers.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for sq in subquestions:
        for claim in sq.get("claims", []):
            for url in claim.get("sources", []):
                if url and url not in seen:
                    seen.add(url)
                    ordered.append(url)
        for url in (sq.get("sources") or []):
            if url and url not in seen:
                seen.add(url)
                ordered.append(url)
    url_to_num = {url: i for i, url in enumerate(ordered, start=1)}
    return ordered, url_to_num


def _cite(sources: list[str], url_to_num: dict) -> str:
    """Render a claim's source URLs as sorted citation markers, e.g. '[2][5]'."""
    nums = sorted({url_to_num[u] for u in sources if u in url_to_num})
    return "".join(f"[{n}]" for n in nums)


def _format_subquestions_for_writer(subquestions: list[dict], url_to_num: dict) -> str:
    """Render each sub-question's research, annotating every claim with the exact
    citation number(s) the writer should reuse."""
    lines = []
    for sq in subquestions:
        verified_label = "VERIFIED" if sq.get("verified") else "UNVERIFIED (max retries reached)"
        lines.append(f"--- Sub-question {sq['id']} [{verified_label}] ---")
        lines.append(f"Question: {sq['question']}")
        lines.append(f"Summary: {sq.get('research_summary') or 'No summary available.'}")
        lines.append("Claims (cite with the shown number(s)):")
        for claim in sq.get("claims", []):
            cite = _cite(claim.get("sources", []), url_to_num)
            tags = ", ".join(t for t in [
                f"confidence: {claim.get('confidence')}" if claim.get("confidence") else None,
                f"source: {claim.get('source_type')}" if claim.get("source_type") else None,
            ] if t)
            tag_str = f" ({tags})" if tags else ""
            lines.append(f"  - {claim.get('claim', '')} {cite}{tag_str}")

        data_points = sq.get("key_data_points", [])
        if data_points:
            lines.append("Key data points (use these specifics explicitly in the prose):")
            for dp in data_points:
                lines.append(f"  - {dp}")

        nuances = sq.get("nuances", [])
        if nuances:
            lines.append("Nuances / caveats (reflect these honestly):")
            for n in nuances:
                lines.append(f"  - {n}")
        lines.append("")
    return "\n".join(lines)


def _format_analysis(analysis: dict | None) -> str:
    """Render the Analyst's cross-cutting output into a block for the writer."""
    if not analysis:
        return "(No cross-cutting analysis was produced.)"

    def _section(title: str, items: list) -> list[str]:
        if not items:
            return []
        out = [f"{title}:"]
        out.extend(f"  - {item}" for item in items)
        return out

    lines = []
    lines += _section("Key insights (basis for the 'Key Insights & Analysis' section)",
                      analysis.get("key_insights", []))
    lines += _section("Tensions & contradictions", analysis.get("tensions", []))
    lines += _section("Implications (the 'so what')", analysis.get("implications", []))
    lines += _section("Open questions the research did not resolve", analysis.get("open_questions", []))
    return "\n".join(lines) if lines else "(No cross-cutting analysis was produced.)"


def _format_source_list(ordered_sources: list[str]) -> str:
    """The canonical numbered source list shown to the writer for citing."""
    return "\n".join(f"[{i}] {url}" for i, url in enumerate(ordered_sources, start=1))


def _render_sources_section(ordered_sources: list[str]) -> str:
    """The Sources section appended deterministically to the final report."""
    if not ordered_sources:
        return "## Sources\n\n_No sources were available._"
    lines = ["## Sources", ""]
    lines += [f"{i}. {url}" for i, url in enumerate(ordered_sources, start=1)]
    return "\n".join(lines)


def write_report(
    topic: str,
    verified_subquestions: list[dict],
    analysis: dict | None = None,
    logger=None,
) -> str:
    """
    Synthesise all researched sub-questions into one structured, cited report,
    then run an Editor revision pass over the draft to deepen and tighten it.

    The source numbering and final "## Sources" list are built deterministically
    here (not left to the LLM), so the inline [n] citations always line up with a
    complete, correctly numbered reference list.

    Args:
        topic:                  The original research topic.
        verified_subquestions:  List of subquestion dicts from ResearchState.
        analysis:               Cross-cutting output from the Analyst agent.
        logger:                 Optional callable(str) to surface progress in the
                                live run log (e.g. the editor step).

    Returns:
        The final report as a Markdown string (with an appended Sources section).

    Raises:
        RuntimeError: if the draft could not be generated at all.
    """
    def _log(msg: str) -> None:
        if logger:
            try:
                logger(msg)
            except Exception:  # noqa: BLE001 — logging must never break the run
                pass
    if not verified_subquestions:
        return "# Report\n\nNo research was completed. Cannot generate a report."

    ordered_sources, url_to_num = _build_source_map(verified_subquestions)

    formatted_research = _format_subquestions_for_writer(verified_subquestions, url_to_num)
    formatted_analysis = _format_analysis(analysis)
    source_list = _format_source_list(ordered_sources)

    user_message = (
        f"{current_date_context()}"
        f"Research Topic: {topic}\n\n"
        f"=== SOURCE LIST (cite these numbers inline as [n]) ===\n"
        f"{source_list or '(no sources)'}\n\n"
        f"=== Researched Sub-questions ===\n\n"
        f"{formatted_research}\n\n"
        f"=== Cross-cutting analysis (use for 'Key Insights & Analysis' and "
        f"'Open Questions & Limitations') ===\n"
        f"{formatted_analysis}"
    )

    try:
        report = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.4,
            # A 1100-1700 word report is ~1600-2500 tokens; 4500 leaves headroom
            # without letting the model ramble into a 4,500-word draft that then
            # costs just as long again to edit.
            max_tokens=4500,
            quality_first=True,
        )
    except Exception as e:
        # Re-raise so the orchestrator/service marks the run FAILED. Returning a
        # fallback markdown string here would surface as a "completed" report
        # whose body is silently an error message — the run must not look
        # successful when the report was never generated.
        print(f"[writer.py] ERROR calling Groq API: {e}", file=sys.stderr)
        raise RuntimeError(f"Writer agent failed to generate the report: {e}") from e

    if not report or not report.strip():
        print("[writer.py] ERROR: Groq returned an empty response.", file=sys.stderr)
        raise RuntimeError("Writer agent returned an empty report.")

    # ── Editor / revise pass ──────────────────────────────────────────────────
    # Best-effort second pass that critiques the draft against the evidence and
    # rewrites it deeper + de-padded + better-cited. Falls back to the draft on
    # any failure or a suspiciously short result, so it can only improve the
    # report, never break the run.
    _log("[Editor] Revising the draft for depth, citations & flow…")
    try:
        from research_agent.agents.editor import revise_report
        evidence_context = (
            f"{formatted_research}\n\n"
            f"=== Cross-cutting analysis ===\n{formatted_analysis}"
        )
        revised = revise_report(topic, report, evidence_context, source_list)
        if revised and revised.strip() and len(revised.strip()) >= 0.5 * len(report.strip()):
            report = revised
            _log("[Editor] Revision complete.")
        else:
            _log("[Editor] Revision too short — keeping the original draft.")
    except Exception as e:  # noqa: BLE001 — editing is an enhancement, not required
        print(f"[writer.py] editor pass skipped ({e}); using draft.", file=sys.stderr)
        _log("[Editor] Revision unavailable — keeping the original draft.")

    # Strip any Sources section the model wrote anyway, then append the canonical one.
    report = _strip_trailing_sources(report)
    return f"{report.rstrip()}\n\n{_render_sources_section(ordered_sources)}\n"


def _strip_trailing_sources(report: str) -> str:
    """Remove a Sources/References section if the model added one despite
    instructions, so we don't end up with two."""
    lines = report.splitlines()
    for i, line in enumerate(lines):
        heading = line.strip().lower().lstrip("#").strip()
        if line.strip().startswith("#") and heading in ("sources", "references", "source list"):
            return "\n".join(lines[:i])
    return report
