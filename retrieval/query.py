"""
retrieval/query.py
------------------
Embed a user query and retrieve the top-k most similar chunks from Chroma.
"""

import sys
from ingestion.embedder import embed_text
from ingestion.store import get_collection


def retrieve(query: str, k: int = 4, source: str = None) -> list[dict]:
    """
    Retrieve top-k chunks most similar to *query*.

    Returns a list of dicts: [{text, source, page, score, id}, ...]
    Scores are cosine similarity (0–1), converted from Chroma's distance.
    """
    if not query or not query.strip():
        return []

    col = get_collection()
    if col.count() == 0:
        return []

    embedding = embed_text(query)

    kwargs = {"query_embeddings": [embedding], "n_results": min(k, col.count())}
    if source:
        kwargs["where"] = {"source": source}

    try:
        results = col.query(**kwargs)
    except Exception as e:
        print(f"[retrieval] query error: {e}", file=sys.stderr)
        return []

    chunks = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else 1.0
        score = max(0.0, 1.0 - dist)
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", 0),
            "score": round(score, 4),
            "id": ids[i] if i < len(ids) else "",
        })

    return chunks
