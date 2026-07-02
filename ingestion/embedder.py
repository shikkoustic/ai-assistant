"""
ingestion/embedder.py
---------------------
Embeds text chunks using sentence-transformers (all-MiniLM-L6-v2).

Runs entirely locally — no API key, no internet required after the
first model download (~90 MB, cached by HuggingFace in ~/.cache).

The model is loaded once at module import time so that repeated calls
to embed_chunks() don't reload it on every ingestion.
"""

from __future__ import annotations

import sys

from sentence_transformers import SentenceTransformer

# ── model ─────────────────────────────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton)."""
    global _model
    if _model is None:
        print(f"[embedder] Loading model '{MODEL_NAME}' (first run downloads ~90 MB)…", file=sys.stderr)
        _model = SentenceTransformer(MODEL_NAME)
        print(f"[embedder] Model loaded.", file=sys.stderr)
    return _model
# ─────────────────────────────────────────────────────────────────────────────


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Add an 'embedding' key (list[float]) to each chunk dict.

    Args:
        chunks: Output of chunk_pages — list of chunk dicts.

    Returns:
        Same list, each dict now containing:
            { ..., "embedding": list[float] }  # 384-dim vector
    """
    # An empty chunk list is legitimate (e.g. a page that was all whitespace).
    # Guard here so we never index into an empty vectors array below.
    if not chunks:
        print("[embedder] No chunks to embed — skipping.", file=sys.stderr)
        return chunks

    model = _get_model()
    texts = [c["text"] for c in chunks]

    print(f"[embedder] Embedding {len(texts)} chunks…", file=sys.stderr)
    vectors = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()

    print(f"[embedder] Done — embedding dim: {len(vectors[0])}", file=sys.stderr)
    return chunks


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string for retrieval.

    Args:
        query: The user's question.

    Returns:
        384-dimensional embedding as list[float].

    Raises:
        ValueError: if the query is empty/whitespace (an empty-string embedding
                    returns meaningless nearest neighbours with confident scores).
    """
    if not query or not query.strip():
        raise ValueError("Cannot embed an empty query.")

    model = _get_model()
    vector = model.encode(query, convert_to_numpy=True)
    return vector.tolist()
