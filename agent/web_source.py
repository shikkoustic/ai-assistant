"""
agent/web_source.py
-------------------
Fetch REAL web page content for the study agent's "no uploaded material"
fallback — so an answer with nothing uploaded is grounded in full page text,
not one-sentence search snippets.

Source priority (best first, each degrades gracefully to the next):
  1. Tavily "advanced" search with full raw page text — reuses the same
     quality-filtered searcher the Research Agent uses (authority ranking,
     social/forum/video domains excluded). Needs TAVILY_API_KEY.
  2. Jina Reader (https://r.jina.ai/<url>) — free, no key: turns any URL into
     clean extracted text. Used to ENRICH results whose Tavily raw text came
     back thin, and (optionally) to read a couple of pages in full.
  3. DuckDuckGo snippets (ddgs) — free, no key: last-resort short snippets when
     no Tavily key is configured at all.

Returns a list of {"title", "url", "text"} dicts ready to chunk + embed.
"""

from __future__ import annotations

import sys
import urllib.parse
import urllib.request

# Reuse the Research Agent's quality-filtered Tavily search (single source of
# truth for web search) rather than re-implementing it here.
from research_agent.tools.search import web_search as _tavily_search

_JINA_ENDPOINT = "https://r.jina.ai/"
_JINA_TIMEOUT = 15
_MAX_CHARS_PER_PAGE = 6000    # keep prompts within free-tier token budgets
_THIN_TEXT_LEN = 800          # below this, try to enrich via Jina
_ENRICH_TOP_N = 3             # only enrich the top few (Jina calls are slower)


def jina_extract(url: str, timeout: int = _JINA_TIMEOUT) -> str | None:
    """Fetch clean full-text for a URL via Jina Reader (free, no key).

    Returns the extracted text (capped), or None on any failure.
    """
    if not url:
        return None
    try:
        req = urllib.request.Request(
            _JINA_ENDPOINT + url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; StudyAI/1.0)",
                # Ask Jina for plain text rather than markdown with images.
                "X-Return-Format": "text",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="ignore").strip()
        if not text:
            return None
        return text[:_MAX_CHARS_PER_PAGE]
    except Exception as e:  # noqa: BLE001 — enrichment is best-effort
        print(f"[web_source] Jina extract failed for {url}: {e}", file=sys.stderr)
        return None


def _ddg_snippets(query: str, max_results: int) -> list[dict]:
    """Last-resort: DuckDuckGo text snippets (no API key)."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(f"{query} explanation", max_results=max_results))
    except Exception as e:  # noqa: BLE001
        print(f"[web_source] DDG fallback failed: {e}", file=sys.stderr)
        return []

    pages = []
    for r in results:
        body = (r.get("body") or "").strip()
        if not body:
            continue
        title = r.get("title", "")
        pages.append({
            "title": title,
            "url": r.get("href", ""),
            "text": f"{title}\n\n{body}" if title else body,
        })
    return pages


def fetch_web_context(query: str, max_results: int = 5, enrich: bool = True) -> list[dict]:
    """Return real web page content for *query* as [{title, url, text}, ...].

    Prefers Tavily full page text; enriches thin pages via Jina Reader; falls
    back to DuckDuckGo snippets when Tavily is unavailable. Never raises —
    returns [] if every source fails.
    """
    tavily_results: list[dict] = []
    try:
        tavily_results = _tavily_search(query, max_results=max_results)
    except Exception as e:  # noqa: BLE001 — fall through to DDG
        print(f"[web_source] Tavily search failed: {e}", file=sys.stderr)

    if tavily_results:
        pages: list[dict] = []
        for i, r in enumerate(tavily_results):
            url = r.get("url", "")
            text = (r.get("raw_text") or r.get("content") or "").strip()
            # Enrich the top few thin results with a full Jina read.
            if enrich and url and i < _ENRICH_TOP_N and len(text) < _THIN_TEXT_LEN:
                jina_text = jina_extract(url)
                if jina_text and len(jina_text) > len(text):
                    text = jina_text
            if text:
                pages.append({
                    "title": r.get("title", ""),
                    "url": url,
                    "text": text[:_MAX_CHARS_PER_PAGE],
                })
        if pages:
            print(f"[web_source] Tavily returned {len(pages)} full-text page(s) "
                  f"for '{query}'.", file=sys.stderr)
            return pages

    # No Tavily key / no results — degrade to snippet search.
    print(f"[web_source] Falling back to DuckDuckGo snippets for '{query}'.", file=sys.stderr)
    return _ddg_snippets(query, max_results)
