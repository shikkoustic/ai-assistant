"""
research/service.py
--------------------
In-memory session manager for Research Agent mode.

research_agent.orchestrator.run_research_pipeline is a fully synchronous,
blocking pipeline (Planner -> multi-angle Search -> Researcher -> Critic
retry loop -> Analyst -> Writer, ~20-30 sequential Groq/Tavily calls, a few
minutes per topic). This wraps it in a background thread so the API can
return immediately and the frontend polls for progress — the same threading
+ polling shape as the original standalone Flask app
(research_agent/app.py), just exposed as JSON instead of server-rendered
HTML, and with a real live log (from the pipeline's own `logger` callback)
instead of a client-side timer that fakes progress.

Sessions live in-process memory only — they don't survive a backend
restart. The frontend persists completed reports to localStorage, and on
reload resumes polling any session that was still in_progress.
"""

from __future__ import annotations

import copy
import re
import sys
import threading
import traceback
import uuid
from datetime import datetime, timezone

import markdown as _markdown

from research_agent.orchestrator import run_research_pipeline

_MAX_LOG_LINES = 500

_sessions: dict[str, dict] = {}
_lock = threading.Lock()

# The Writer often ends a report with a plain "Sources" list of bare URLs
# (no markdown link syntax), and python-markdown's core renderer only
# auto-links URLs wrapped in angle brackets (<https://...>) — bare ones stay
# as plain, unclickable text. Wrap bare URLs in angle brackets before
# conversion so they become real <a> links. Skips URLs already inside
# markdown link syntax (immediately preceded by "](") or already
# angle-bracketed, and strips trailing sentence punctuation from the match.
_BARE_URL_RE = re.compile(r'(?<!\]\()(?<!<)https?://[^\s<>]+')


def _autolink_bare_urls(text: str) -> str:
    def _wrap(match: re.Match) -> str:
        url = match.group(0)
        trailing = ""
        while url and url[-1] in '.,;:!?)"\'':
            trailing = url[-1] + trailing
            url = url[:-1]
        return f"<{url}>{trailing}"
    return _BARE_URL_RE.sub(_wrap, text)


def _new_session(topic: str, session_id: str) -> dict:
    return {
        "id":            session_id,
        "topic":         topic,
        "status":        "in_progress",   # in_progress | completed | failed
        "created_at":    datetime.now(timezone.utc).isoformat(),
        "log":           [],
        "subquestions":  [],
        "analysis":      {},
        "report":        None,
        "report_html":   None,
        "error":         None,
    }


def _append_log(session_id: str, message: str) -> None:
    with _lock:
        session = _sessions.get(session_id)
        if session is None:
            return
        session["log"].append(message)
        if len(session["log"]) > _MAX_LOG_LINES:
            session["log"] = session["log"][-_MAX_LOG_LINES:]


def _run_pipeline(session_id: str, topic: str) -> None:
    try:
        result = run_research_pipeline(
            topic=topic,
            logger=lambda msg: _append_log(session_id, msg),
        )
        report_html = _markdown.markdown(
            _autolink_bare_urls(result["report"]),
            extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
        )
        with _lock:
            session = _sessions.get(session_id)
            if session is None:
                return
            session.update({
                "status":       "completed",
                "subquestions": result["subquestions"],
                "analysis":     result.get("analysis", {}),
                "report":       result["report"],
                "report_html":  report_html,
            })
    except Exception as exc:  # noqa: BLE001
        # Log the full traceback for debugging, but show the USER a clean,
        # actionable message — not a raw provider quota-JSON dump.
        print(f"[research.service] pipeline failed for session {session_id}:\n"
              f"{traceback.format_exc()}", file=sys.stderr)
        with _lock:
            session = _sessions.get(session_id)
            if session is None:
                return
            session.update({"status": "failed", "error": _friendly_error(exc)})


_QUOTA_HINTS = (
    "rate limit", "rate_limit", "quota", "resource_exhausted", "429",
    "exhausted", "too many requests", "free-models-per-day", "free_tier",
)


def _friendly_error(exc: Exception) -> str:
    """Turn a pipeline exception into a short, user-facing message."""
    text = str(exc).lower()
    if any(h in text for h in _QUOTA_HINTS):
        return (
            "The free-tier LLM quotas are currently exhausted or rate-limited, so "
            "the research run couldn't finish. Research makes 30–40 model calls, "
            "which burns through free limits quickly.\n\n"
            "What to do:\n"
            "• Wait a few minutes and try again (per-minute limits recover), or\n"
            "• Try a narrower topic (fewer sub-questions = fewer calls), or\n"
            "• Add a little OpenRouter credit for a much higher daily allowance.\n\n"
            "The study assistant (chat, documents) still works — it uses far fewer calls."
        )
    if "too large" in text or "reduce your message size" in text:
        return ("This topic produced prompts too large for the available free-tier "
                "models. Try a narrower, more specific topic.")
    # Unknown failure — a short, non-scary summary.
    short = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__
    return f"The research run failed: {short}"


def start_research(topic: str) -> str:
    """Create a session and launch the pipeline in a background thread.

    Returns the new session id.
    Raises ValueError if topic is blank.
    """
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("Topic cannot be empty.")

    session_id = uuid.uuid4().hex
    with _lock:
        _sessions[session_id] = _new_session(topic, session_id)

    thread = threading.Thread(target=_run_pipeline, args=(session_id, topic), daemon=True)
    thread.start()
    return session_id


def get_session(session_id: str) -> dict | None:
    """Return a deep copy of the session dict (without bulky internals), or None.

    A *deep* copy is essential: the caller (FastAPI) JSON-encodes this dict
    outside the lock, while the worker thread keeps appending to the live
    session's `log`/`subquestions`/`analysis`. A shallow `dict(session)` would
    share those nested containers, causing "list changed size during iteration"
    / torn reads mid-serialization. Deep-copying inside the lock snapshots them.

    Each sub-question also carries its raw `search_results` — the full Tavily
    payloads, including ~5k characters of extracted page text per source. That's
    roughly 264 KB per session of data the client never displays, re-sent on
    every 4-second poll and then persisted to localStorage (whose ~5 MB quota it
    exhausts after a dozen-odd sessions, silently killing history). It's internal
    pipeline state, so strip it from the API view.
    """
    with _lock:
        session = _sessions.get(session_id)
        if session is None:
            return None
        snapshot = copy.deepcopy(session)

    for sq in snapshot.get("subquestions") or []:
        sq.pop("search_results", None)
    return snapshot


def delete_session(session_id: str) -> bool:
    """Remove a session. Returns True if it existed."""
    with _lock:
        return _sessions.pop(session_id, None) is not None
