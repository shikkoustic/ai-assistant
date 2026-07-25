"""
ingestion/outline.py
--------------------
Turn a document's raw text into a STRUCTURED study outline.

Flat chunk-RAG is great for answering a specific question, but it has no idea
what the document's *structure* is — so it can't walk a student through a
chapter section by section. This module adds that structure: it asks the LLM
(quality tier, via the model router) to read the document and produce a clean,
ordered outline —

    {
      "title":   "...",                  # a clean title for the document
      "summary": "...",                  # 2-4 sentence overview of the whole thing
      "sections": [
        {"title": "...", "summary": "...", "key_concepts": ["...", "..."]},
        ...
      ]
    }

Each section becomes a study unit: the "study this document" view lists them,
and teaching a section retrieves the chunks relevant to that section's title +
key concepts (scoped to this document) and teaches them, grounded but augmented.

Generation is best-effort — build_outline never raises; on any failure it
returns a minimal single-section fallback so the document is still usable.
"""

from __future__ import annotations

import sys

from llm.router import complete_prompt, AllModelsFailedError
from research_agent.json_utils import extract_json

# How much document text to feed the model. Most course PDFs (a chapter, a set
# of lecture notes) fit comfortably; for a very long document we outline the
# leading portion rather than blowing the token budget on a fallback model.
_MAX_DOC_CHARS = 40_000


_SYSTEM_PROMPT = """\
You are an expert study guide who turns raw academic material (a textbook \
chapter, lecture notes, a paper, a set of slides) into a clean, ordered outline \
a student can learn from section by section.

Given the document text, produce a JSON object EXACTLY in this shape:
{
  "title": "A clean, specific title for this document",
  "summary": "2-4 sentences: what this document covers and why it matters.",
  "sections": [
    {
      "title": "A descriptive section title reflecting an ACTUAL topic in the document",
      "summary": "1-2 sentences describing what this section teaches.",
      "key_concepts": ["term or idea 1", "term or idea 2", "term or idea 3"]
    }
  ]
}

Rules:
- Produce 5-12 sections that follow the document's ACTUAL structure and order. If
  the document has headings/chapters, mirror them; otherwise segment by topic.
- Every section title must correspond to real content in the document — never
  invent topics the document doesn't cover.
- key_concepts: 3-6 specific terms, names, formulas, or ideas a student must
  understand for that section (these drive later retrieval, so be concrete).
- Cover the whole document from start to finish, not just the beginning.
- Respond with ONLY the JSON object. No prose, no markdown, no code fences."""


def _normalise(data) -> dict | None:
    """Validate/coerce the LLM output into the expected outline shape, or None."""
    if not isinstance(data, dict):
        return None
    sections_in = data.get("sections")
    if not isinstance(sections_in, list) or not sections_in:
        return None

    sections = []
    for s in sections_in:
        if not isinstance(s, dict):
            continue
        title = str(s.get("title") or "").strip()
        if not title:
            continue
        concepts = s.get("key_concepts")
        concepts = [str(c).strip() for c in concepts if str(c).strip()] if isinstance(concepts, list) else []
        sections.append({
            "title": title,
            "summary": str(s.get("summary") or "").strip(),
            "key_concepts": concepts[:8],
        })

    if not sections:
        return None

    return {
        "title": str(data.get("title") or "").strip(),
        "summary": str(data.get("summary") or "").strip(),
        "sections": sections,
    }


def _fallback(source: str, pages: list[dict]) -> dict:
    """Minimal single-section outline so a document is still usable if the LLM
    step fails (bad JSON, all providers exhausted, etc.)."""
    return {
        "title": source,
        "summary": "",
        "sections": [{
            "title": "Full document",
            "summary": "Outline generation was unavailable — study the whole document.",
            "key_concepts": [],
        }],
        "degraded": True,
    }


def build_outline(source: str, pages: list[dict]) -> dict:
    """
    Produce a structured study outline for a document.

    Args:
        source: The document's source name (filename / youtube id).
        pages:  Page dicts from the loader ([{page, text, source}]).

    Returns:
        The outline dict (see module docstring). Always returns something usable
        — a degraded single-section fallback if generation fails.
    """
    full_text = "\n\n".join((p.get("text") or "") for p in pages).strip()
    if not full_text:
        return _fallback(source, pages)

    truncated = len(full_text) > _MAX_DOC_CHARS
    doc_text = full_text[:_MAX_DOC_CHARS]
    note = "\n\n[Document truncated for outlining — cover what is shown.]" if truncated else ""

    user_message = f"Document: {source}\n\n{doc_text}{note}"

    try:
        raw = complete_prompt(
            _SYSTEM_PROMPT, user_message,
            tier="quality", json_mode=True, temperature=0.2, max_tokens=2500,
        )
        outline = _normalise(extract_json(raw))
    except AllModelsFailedError as e:
        print(f"[outline] LLM unavailable for '{source}': {e}", file=sys.stderr)
        return _fallback(source, pages)
    except Exception as e:  # noqa: BLE001 — bad JSON etc.; degrade gracefully
        print(f"[outline] failed to build outline for '{source}': {e}", file=sys.stderr)
        return _fallback(source, pages)

    if outline is None:
        return _fallback(source, pages)

    if not outline["title"]:
        outline["title"] = source
    print(f"[outline] '{source}': {len(outline['sections'])} section(s).", file=sys.stderr)
    return outline
