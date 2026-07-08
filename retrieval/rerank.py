"""
retrieval/rerank.py
-------------------
Cross-encoder reranking of retrieved chunks.

Dense vector search (all-MiniLM bi-encoder) is fast but coarse: it embeds the
query and each chunk independently, so it often ranks a loosely-related chunk
above the one that actually answers the question. A cross-encoder reads the
(query, chunk) pair *together* and scores true relevance — far more accurate,
but too slow to run over the whole collection. So the pipeline is:

    dense search (get ~top 12-16 candidates)  →  cross-encoder rerank  →  top-k

This runs fully locally (no API key) via sentence-transformers, using the small
ms-marco-MiniLM cross-encoder (~80 MB, cached after first download).
"""

from __future__ import annotations

import sys

from sentence_transformers import CrossEncoder

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    """Lazy-load the cross-encoder (singleton) so importing this module — or
    the retrieval layer — doesn't pay the model-load cost until a rerank
    actually happens."""
    global _model
    if _model is None:
        print(f"[rerank] Loading cross-encoder '{_MODEL_NAME}' (first run downloads ~80 MB)…",
              file=sys.stderr)
        _model = CrossEncoder(_MODEL_NAME)
        print("[rerank] Cross-encoder loaded.", file=sys.stderr)
    return _model


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """
    Reorder *chunks* by cross-encoder relevance to *query* and return the top_k.

    Each returned chunk gets a "rerank_score" (float) and a refreshed 1-indexed
    "rank". The original "score" (cosine similarity) is left untouched so
    downstream threshold checks (e.g. web_fallback.should_fallback) keep working.

    Falls back to the input order (sliced to top_k) if reranking is impossible.
    """
    if not chunks:
        return chunks
    if len(chunks) <= 1:
        return chunks[:top_k]

    model = _get_model()
    pairs = [(query, c.get("text", "")) for c in chunks]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
    for i, chunk in enumerate(ranked, start=1):
        chunk["rank"] = i
    return ranked
