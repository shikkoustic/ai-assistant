"""
orchestrator.py — Reusable pipeline function for the multi-agent research assistant.

Exposes a single callable:
    run_research_pipeline(topic: str) -> dict

Encapsulates the full flow:
    Planner → [Search → Research → Critic → retry loop] × N → Writer

Returns a clean dict with the final state and report. Does not print anything
itself — all console output lives in main.py, and Phase 4's Flask frontend
will call this function directly.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

from research_agent.state import ResearchState
from research_agent.agents.planner import plan_research
from research_agent.agents.researcher import (
    research_subquestion, refine_search_query, generate_search_angles, detect_recency,
)
from research_agent.agents.critic import critique_research
from research_agent.agents.analyst import analyse_findings
from research_agent.agents.writer import write_report
from research_agent.tools.search import web_search

MAX_RETRIES = 2
# Cap on merged sources fed to the researcher after multi-angle search — enough
# for depth without blowing the free-tier token budget.
MAX_MERGED_SOURCES = 9
# How many sub-questions to research concurrently. They're independent, so this
# cuts the wall-clock several-fold. The planner produces 3-5, so 6 lets a whole
# run go wide at once; the router still backs off on rate limits.
MAX_PARALLEL_SUBQUESTIONS = 6
# The 2-3 multi-angle queries for one sub-question are independent too — running
# them concurrently removes ~2 sequential Tavily round-trips per sub-question.
MAX_PARALLEL_SEARCHES = 3


# ── Internal helpers ──────────────────────────────────────────────────────────

def _multi_angle_search(question: str, log: callable, recency: str | None = None) -> list[dict]:
    """Search the sub-question from multiple angles and merge unique results.

    Runs the literal question plus 2 LLM-generated complementary queries (data
    angle + mechanism angle), dedupes by URL, and keeps the highest-scoring
    sources. This is what gives each sub-question real breadth instead of one
    thin search.

    The queries are independent, so they're issued CONCURRENTLY — Tavily's
    "advanced" search is several seconds per call, and doing 3 sequentially was
    a significant chunk of each sub-question's wall-clock.
    """
    queries = [question]
    angles = generate_search_angles(question)
    queries.extend(angles)
    if angles:
        log(f"    → Angles: {' | '.join(angles)}")

    with ThreadPoolExecutor(max_workers=min(len(queries), MAX_PARALLEL_SEARCHES)) as ex:
        batches = list(ex.map(
            lambda q: web_search(query=q, max_results=6, recency=recency), queries
        ))

    merged: dict[str, dict] = {}
    for batch in batches:
        for r in batch:
            url = r.get("url")
            if url and url not in merged:
                merged[url] = r

    results = sorted(merged.values(), key=lambda r: r.get("score", 0.0), reverse=True)
    results = results[:MAX_MERGED_SOURCES]
    log(f"    → Multi-angle search: {len(results)} unique source(s) from {len(queries)} quer(y/ies).")
    return results

def _run_research_pass(
    sq_id: int,
    question: str,
    search_query: str,
    state: ResearchState,
    log: callable,
    critic_feedback: str | None = None,
    recency: str | None = None,
) -> dict | None:
    """
    One full research pass: web_search → research_subquestion → state update.
    Returns the research_output dict, or None on failure.
    """
    pass_label = "retry" if critic_feedback else "initial"

    if critic_feedback:
        # Retry: use the single targeted query aimed at the critic's gap.
        log(f"    → [{pass_label}] Searching: \"{search_query}\"")
        search_results = web_search(query=search_query, max_results=6, recency=recency)
    else:
        # Initial: broaden with multi-angle search for depth.
        log(f"    → [{pass_label}] Multi-angle searching: \"{search_query}\"")
        search_results = _multi_angle_search(search_query, log, recency=recency)

    state.update_subquestion(sq_id, {"search_results": search_results})

    if not search_results:
        log(f"    ⚠  No search results returned.")
        return None

    log(f"    → [{pass_label}] {len(search_results)} result(s). Running Research Agent...")
    try:
        research_output = research_subquestion(
            subquestion=question,
            search_results=search_results,
            critic_feedback=critic_feedback,
        )
    except Exception as e:
        log(f"    ⚠  Research Agent failed: {e}")
        return None

    sources = []
    for claim in research_output.get("claims", []):
        for url in claim.get("sources", []):
            if url and url not in sources:
                sources.append(url)

    state.update_subquestion(
        sq_id,
        {
            "research_summary": research_output.get("summary", ""),
            "sources": sources,
            "claims": research_output.get("claims", []),
            "key_data_points": research_output.get("key_data_points", []),
            "nuances": research_output.get("nuances", []),
        },
    )

    n_claims = len(research_output.get("claims", []))
    n_data = len(research_output.get("key_data_points", []))
    log(f"    → [{pass_label}] {n_claims} claim(s), {n_data} data point(s) extracted.")
    return research_output


def _run_critique(
    sq_id: int,
    question: str,
    research_output: dict,
    state: ResearchState,
    log: callable,
) -> dict | None:
    """
    Run the Critic Agent on a research output. Updates critic_feedback in state.
    Returns the critique dict, or None on failure.
    """
    log(f"    → Running Critic Agent...")
    try:
        critique = critique_research(
            subquestion=question,
            research_summary=research_output,
        )
    except Exception as e:
        log(f"    ⚠  Critic Agent failed: {e}")
        return None

    state.update_subquestion(sq_id, {"critic_feedback": critique.get("specific_feedback")})
    log(f"    → Verdict  : {critique.get('verdict', 'UNKNOWN')}")
    log(f"    → Reasoning: {critique.get('reasoning', '')}")
    return critique


def _process_subquestion(
    sq: dict, state: ResearchState, log: callable, recency: str | None = None
) -> None:
    """
    Fully research ONE sub-question: initial multi-angle research pass, then the
    Critic → retry loop until APPROVED or MAX_RETRIES. Self-contained and
    independent of the other sub-questions, so it's safe to run in its own
    thread. All failures degrade gracefully (the sub-question is just left
    unverified) rather than aborting the whole pipeline.
    """
    sq_id = sq["id"]
    question = sq["question"]

    log(f"{'─' * 60}")
    log(f"[Sub-question {sq_id}] {question}")

    # Initial research pass
    research_output = _run_research_pass(sq_id, question, question, state, log, recency=recency)
    if research_output is None:
        log(f"  ⚠  [{sq_id}] No research output. Skipping critique.")
        return

    # Critique + retry loop
    while True:
        critique = _run_critique(sq_id, question, research_output, state, log)

        if critique is None:
            log(f"  ⚠  [{sq_id}] Critic failed. Accepting current research unverified.")
            break

        verdict = critique.get("verdict", "UNKNOWN")
        if verdict == "APPROVED":
            state.update_subquestion(sq_id, {"verified": True})
            log(f"  ✅ Sub-question {sq_id} APPROVED.\n")
            break

        # NEEDS_MORE_RESEARCH (or any non-APPROVED verdict)
        retry_count = sq["retry_count"] + 1
        state.update_subquestion(sq_id, {"retry_count": retry_count})

        if retry_count >= MAX_RETRIES:
            log(f"  ⚠️  Sub-question {sq_id} hit max retries ({MAX_RETRIES}). "
                f"Proceeding with best available research.\n")
            break

        specific_feedback = critique.get("specific_feedback", "")
        log(f"  → [{sq_id}] Retry {retry_count}/{MAX_RETRIES}: \"{specific_feedback}\"")

        new_query = refine_search_query(question, specific_feedback)
        research_output = _run_research_pass(
            sq_id, question, new_query, state, log,
            critic_feedback=specific_feedback, recency=recency,
        )
        if research_output is None:
            log(f"  ⚠  [{sq_id}] Retry returned no output. Stopping retries.")
            break


# ── Public pipeline function ──────────────────────────────────────────────────

def run_research_pipeline(topic: str, logger: callable = None) -> dict:
    """
    Run the full multi-agent research pipeline for a given topic.

    Args:
        topic:  The research topic string.
        logger: Optional callable for progress messages (e.g. print, or a
                Flask SSE emitter in Phase 4). Defaults to a no-op so this
                function is silent when called from the frontend.

    Returns:
        {
            "topic":        str,
            "subquestions": list[dict],  # full state with summaries/sources/verdicts
            "report":       str,         # final Markdown report
        }

    Raises:
        RuntimeError: if the Planner fails (unrecoverable — no sub-questions means
                      no pipeline to run).
    """
    log = logger if callable(logger) else lambda _: None
    t_start = time.time()

    def _stage(label: str, t0: float) -> None:
        """Log how long a stage took, so slow steps are visible instead of guessed at."""
        log(f"    ⏱  {label} took {time.time() - t0:.0f}s")

    # ── 1. Initialise state ───────────────────────────────────────────────────
    state = ResearchState(topic=topic)

    # ── 2. Planner ────────────────────────────────────────────────────────────
    log("[Planner] Decomposing topic into sub-questions...")
    t0 = time.time()
    try:
        subquestions = plan_research(topic)
    except Exception as e:
        raise RuntimeError(f"Planner failed: {e}") from e
    _stage("planning", t0)

    # Decide once whether this topic needs RECENT sources. Telling the models
    # today's date fixes how they label information; restricting the search
    # window is what actually changes which articles get fetched.
    recency = detect_recency(topic)
    log(f"[Planner] Recency window: {recency or 'none (evergreen topic)'}")

    for sq in subquestions:
        state.add_subquestion(sq)
        log(f"  [{sq['id']}] {sq['question']}")
    log(f"[Planner] {len(subquestions)} sub-question(s) generated.\n")

    # ── 3. Research + Critic loop, run for all sub-questions IN PARALLEL ───────
    # Each sub-question is independent, so we research them concurrently (one
    # worker thread each, bounded) instead of sequentially — the single biggest
    # wall-clock win in the pipeline. Per-future error isolation means one
    # sub-question crashing never aborts the others.
    n = len(state.subquestions)
    workers = min(n, MAX_PARALLEL_SUBQUESTIONS)
    log(f"[Research] Investigating {n} sub-question(s) in parallel "
        f"(up to {workers} at a time)…\n")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_process_subquestion, sq, state, log, recency): sq["id"]
            for sq in state.subquestions
        }
        for future in futures:
            sq_id = futures[future]
            try:
                future.result()
            except Exception as e:  # noqa: BLE001 — isolate one sub-question's failure
                log(f"  ⚠  Sub-question {sq_id} errored: {e}")
    _stage("all sub-question research", t0)

    # ── 4. Analyst (cross-cutting synthesis) ──────────────────────────────────
    log(f"\n{'─' * 60}")
    log("[Analyst] Synthesising cross-cutting insights across all findings...")
    t0 = time.time()
    analysis = analyse_findings(topic=topic, subquestions=state.subquestions)
    state.analysis = analysis
    log(
        f"[Analyst] {len(analysis.get('key_insights', []))} insight(s), "
        f"{len(analysis.get('tensions', []))} tension(s), "
        f"{len(analysis.get('implications', []))} implication(s)."
    )
    _stage("analysis", t0)

    # ── 5. Writer ─────────────────────────────────────────────────────────────
    log(f"{'─' * 60}")
    log("[Writer] Synthesising final report...")

    # Attach research fields to each subquestion dict for the writer
    subquestions_for_writer = []
    for sq in state.subquestions:
        subquestions_for_writer.append({
            "id": sq["id"],
            "question": sq["question"],
            "research_summary": sq.get("research_summary"),
            "claims": sq.get("claims", []),
            "key_data_points": sq.get("key_data_points", []),
            "nuances": sq.get("nuances", []),
            "sources": sq.get("sources", []),
            "verified": sq.get("verified", False),
        })

    t0 = time.time()
    report = write_report(
        topic=topic,
        verified_subquestions=subquestions_for_writer,
        analysis=analysis,
        logger=log,
    )
    _stage("writing + editing", t0)
    log(f"[Writer] Report complete — total run {(time.time() - t_start) / 60:.1f} min.\n")

    return {
        "topic": topic,
        "subquestions": state.subquestions,
        "analysis": analysis,
        "report": report,
    }
