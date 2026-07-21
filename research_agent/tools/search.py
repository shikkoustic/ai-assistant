import sys
from urllib.parse import urlparse
from tavily import TavilyClient
from research_agent.config import TAVILY_API_KEY

# How much of each page's full text to keep. Raw content can be tens of
# thousands of characters; we cap per-source so the researcher prompt stays
# within the free-tier token budget while still getting real depth. The router's
# quality tier now leads with large-context models (the OpenRouter 550B has ~1M
# context), so we can afford more of each page than the old Groq-only 3.5k cap.
_MAX_RAW_CHARS_PER_SOURCE = 5000

# Low-quality / non-citable domains for a research report: social media, video,
# forums, Q&A, and content farms. We ask Tavily to exclude these AND filter
# defensively on our side (in case they slip through). Keeping YouTube/Facebook
# out of a serious report is a major credibility win.
_EXCLUDED_DOMAINS = [
    "youtube.com", "youtu.be", "facebook.com", "twitter.com", "x.com",
    "reddit.com", "quora.com", "pinterest.com", "instagram.com", "tiktok.com",
    "medium.com", "linkedin.com", "threads.net",
]

# Domains we treat as high-authority; results from these are ranked first so the
# researcher reads the most credible material at the top.
_AUTHORITATIVE_HINTS = (
    ".gov", ".edu", ".int", ".org",
    "nasa", "noaa", "wmo", "ipcc", "who.int", "un.org", "worldbank",
    "nature.com", "science.org", "springer", "sciencedirect", "wiley",
    "arxiv.org", "acm.org", "ieee.org", "reuters.com", "apnews.com",
    "bbc.co", "economist.com",
)


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _is_excluded(url: str) -> bool:
    d = _domain(url)
    return any(bad in d for bad in _EXCLUDED_DOMAINS)


def _authority_bonus(url: str) -> float:
    d = _domain(url)
    return 0.15 if any(h in d for h in _AUTHORITATIVE_HINTS) else 0.0


def web_search(query: str, max_results: int = 8, recency: str | None = None) -> list[dict]:
    """
    Search the web using Tavily and return quality-filtered result dicts.

    - Uses *advanced* depth + full page text (raw_content) so the researcher has
      real material to analyse, not one-line snippets.
    - Excludes social/video/forum/content-farm domains (both via Tavily's
      exclude_domains and a local filter) so junk sources never reach the report.
    - Ranks results by relevance, with a bonus for authoritative domains
      (.gov/.edu/major science orgs/wire services), so the best sources lead.

    Args:
        recency: Optional Tavily time_range ("day"/"week"/"month"/"year"). Set for
                 time-sensitive topics so the search actually returns CURRENT
                 articles. Telling the LLM today's date only fixes how it labels
                 what it's given — restricting the search window is what changes
                 which articles get fetched in the first place. Leave None for
                 evergreen topics, where old-but-authoritative sources are fine.

    Each result dict contains: title, url, content (snippet), raw_text, score.
    On any API error, logs and returns [] so the pipeline continues.
    """
    # Tavily rejects queries over 400 characters; refined/multi-angle queries can
    # occasionally exceed that, so truncate defensively (on a word boundary) so a
    # long query degrades to a shorter search instead of an outright error.
    query = (query or "").strip()
    if len(query) > 400:
        query = query[:400].rsplit(" ", 1)[0]

    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        # Over-fetch, then filter/trim locally back down to max_results.
        search_kwargs: dict = {
            "query": query,
            "max_results": max_results + 4,
            "search_depth": "advanced",
            "include_raw_content": True,
            "include_answer": False,
            "exclude_domains": _EXCLUDED_DOMAINS,
        }
        if recency:
            search_kwargs["time_range"] = recency
        response = client.search(**search_kwargs)

        # A tight window can legitimately return nothing; retry unrestricted so a
        # time-sensitive topic degrades to "older sources" instead of no sources.
        if recency and not response.get("results"):
            print(f"[search.py] No results within '{recency}' for '{query[:60]}' — "
                  f"retrying without the time filter.", file=sys.stderr)
            search_kwargs.pop("time_range", None)
            response = client.search(**search_kwargs)

        results = []
        for item in response.get("results", []):
            url = item.get("url", "")
            if not url or _is_excluded(url):
                continue

            raw = item.get("raw_content") or ""
            if raw and len(raw) > _MAX_RAW_CHARS_PER_SOURCE:
                raw = raw[:_MAX_RAW_CHARS_PER_SOURCE] + " …[truncated]"

            results.append(
                {
                    "title": item.get("title", ""),
                    "url": url,
                    "content": item.get("content", ""),
                    "raw_text": raw,
                    "score": item.get("score", 0.0),
                }
            )

        # Rank by relevance + authority bonus; keep the top max_results.
        results.sort(key=lambda r: r.get("score", 0.0) + _authority_bonus(r["url"]), reverse=True)
        return results[:max_results]

    except Exception as e:
        print(f"[search.py] ERROR during web search for query '{query}': {e}", file=sys.stderr)
        return []
