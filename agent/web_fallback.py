"""
agent/web_fallback.py
---------------------
Organic web grounding for the "no relevant uploaded material" fallback.

Flow:
  1. Decide whether the retrieved chunks are relevant enough (score threshold +
     "all chunks are stale web content" check) — see should_fallback().
  2. If not: fetch REAL web page content (Tavily full text + Jina Reader
     extraction, via agent/web_source.py) — not one-line snippets.
  3. Chunk + embed + upsert that page text into Chroma (Phase 1 pipeline).
  4. The caller (agent/nodes.py) then re-queries Chroma for a grounded, cited
     answer.

The ingested web chunks are added to Chroma, so the knowledge base grows
organically as users ask questions on new topics. Because ingestion is now
idempotent per source (see ingestion/store.py), re-asking the same question
refreshes that source's chunks instead of duplicating them.
"""

from __future__ import annotations

import hashlib
import sys

from agent.web_source   import fetch_web_context
from ingestion.chunker  import chunk_pages
from ingestion.embedder import embed_chunks
from ingestion.store    import upsert_chunks

FALLBACK_THRESHOLD = 0.35   # best-chunk similarity below which we fetch the web
WEB_MAX_RESULTS    = 5      # how many web pages to read


def should_fallback(chunks: list[dict]) -> bool:
    """
    Return True if retrieved chunks don't have enough relevant material.
    Triggers when:
      - collection is empty, OR
      - best chunk score < threshold, OR
      - ALL chunks are web-sourced (stale from a previous search on a different topic)
    """
    if not chunks:
        return True
    best_score = max(c["score"] for c in chunks)
    if best_score < FALLBACK_THRESHOLD:
        return True
    # If every chunk is web-sourced, treat as low-quality and re-fetch.
    return all(c.get("source", "").startswith("web:") for c in chunks)


def ingest_web_context(query: str, pages: list[dict]) -> list[str]:
    """
    Ingest fetched web pages ([{title, url, text}]) into Chroma via the Phase 1
    pipeline. Returns the list of source URLs for citation.

    The Chroma source name embeds an 8-char hash of the full query, so two
    distinct queries that share a 60-char prefix don't collide onto the same
    chunk IDs (and overwrite each other's content).
    """
    if not pages:
        return []

    query_hash = hashlib.sha1(query.encode()).hexdigest()[:8]
    source_name = f"web:{query[:60]}:{query_hash}"

    page_dicts, urls = [], []
    for i, p in enumerate(pages, start=1):
        text = (p.get("text") or "").strip()
        if not text:
            continue
        page_dicts.append({"page": i, "text": text, "source": source_name})
        if p.get("url"):
            urls.append(p["url"])

    if not page_dicts:
        return []

    chunks = chunk_pages(page_dicts)
    chunks = embed_chunks(chunks)
    upsert_chunks(chunks)

    print(
        f"[web-fallback] Ingested {len(chunks)} chunks from {len(page_dicts)} "
        f"web page(s) for '{query[:50]}'.",
        file=sys.stderr,
    )
    return urls


def run_web_fallback(query: str) -> tuple[list[str], str]:
    """
    Full fallback pipeline: fetch real web pages → ingest → return
    (source_urls, notice_message).

    If nothing usable is found, returns ([], warning_string) so the caller can
    still attempt an LLM general-knowledge answer.
    """
    pages = fetch_web_context(query, max_results=WEB_MAX_RESULTS)
    if not pages:
        return [], "⚠ Web search returned no results — answering from general knowledge."

    urls = ingest_web_context(query, pages)
    if not urls:
        return [], "⚠ Web pages had no usable text — answering from general knowledge."

    notice = (
        f"ℹ  No relevant uploaded material found.\n"
        f"   Read {len(pages)} web page(s) and grounded the answer in them.\n"
        f"   Sources: " + " | ".join(urls[:3])
    )
    return urls, notice
