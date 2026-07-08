"""
retrieval/query.py
------------------
Retrieves the top-k most relevant chunks for a user query.

Flow:
  1. Embed the query with the same model used during ingestion.
  2. Ask Chroma for the k nearest neighbours (cosine distance).
  3. Return structured results with text, metadata, and score.

This module is intentionally import-safe: it has no side effects at
import time and no dependency on the ingestion pipeline beyond the
shared Chroma collection.
"""

import sys

from ingestion.embedder import embed_query
from ingestion.store   import get_collection

DEFAULT_TOP_K = 4
# When reranking, pull this many dense candidates before the cross-encoder
# picks the final top-k (more candidates = better recall for the reranker).
RERANK_CANDIDATE_MULTIPLIER = 4
RERANK_MIN_CANDIDATES = 12


def retrieve(query: str, k: int = DEFAULT_TOP_K, rerank: bool = True,
             source: str | None = None) -> list[dict]:
    """
    Retrieve the top-k chunks most relevant to *query*.

    With rerank=True (default), dense search fetches a wider candidate set and a
    local cross-encoder reorders it by true relevance before returning top-k —
    markedly better grounding than dense similarity alone.

    Args:
        query:  The user's question in natural language.
        k:      Number of chunks to return (default 4).
        rerank: Apply cross-encoder reranking (default True). Set False to get
                raw dense-similarity order (e.g. for debugging retrieval).
        source: If given, restrict retrieval to chunks from this document
                (used by "study this document" to teach a section from the
                document the student is actually reading).

    Returns:
        List of result dicts, ordered by relevance (best first):
            {
                "rank":         int,    # 1-indexed
                "score":        float,  # cosine similarity (0–1, higher = better)
                "rerank_score": float,  # cross-encoder relevance (only if reranked)
                "text":         str,    # chunk content
                "source":       str,    # originating PDF filename
                "page":         int,    # page number within that PDF
                "chunk_id":     str,    # Chroma document ID
            }
    """
    # 0. Guard against an empty/whitespace query — embedding one yields
    #    meaningless nearest neighbours with confident-looking scores.
    if not query or not query.strip():
        return []

    # 1. Guard against an empty collection (Chroma rejects n_results=0)
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    # 2. Embed the query
    query_vector = embed_query(query)

    # 3. Query Chroma for a candidate set (wider when we're going to rerank).
    candidate_k = max(k * RERANK_CANDIDATE_MULTIPLIER, RERANK_MIN_CANDIDATES) if rerank else k
    query_kwargs = {
        "query_embeddings": [query_vector],
        "n_results": min(candidate_k, count),
        "include": ["documents", "metadatas", "distances"],
    }
    if source:
        query_kwargs["where"] = {"source": source}
    results = collection.query(**query_kwargs)

    # 3. Unpack and convert distance → similarity
    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]
    ids       = results["ids"][0]

    retrieved = []
    for rank, (doc, meta, dist, doc_id) in enumerate(
        zip(docs, metas, distances, ids), start=1
    ):
        # Chroma cosine "distance" = 1 - cosine_similarity, and lives in [0, 2],
        # so 1 - dist can go negative for dissimilar chunks. Clamp to [0, 1] to
        # honour the documented "cosine similarity (0–1)" contract that
        # downstream thresholds (e.g. web_fallback.FALLBACK_THRESHOLD) rely on.
        similarity = round(max(0.0, min(1.0, 1.0 - dist)), 4)
        retrieved.append({
            "rank":     rank,
            "score":    similarity,
            "text":     doc,
            "source":   meta.get("source", "unknown"),
            "page":     meta.get("page", -1),
            "chunk_id": doc_id,
        })

    # 4. Cross-encoder rerank the candidate set down to the final top-k. Imported
    #    lazily so the reranker model only loads when it's actually used, and
    #    guarded so a rerank failure degrades to plain dense order, never a crash.
    if rerank and len(retrieved) > k:
        try:
            from retrieval.rerank import rerank as _rerank
            return _rerank(query, retrieved, k)
        except Exception as e:  # noqa: BLE001 — reranking is an enhancement, not a hard dep
            print(f"[retrieval] rerank unavailable ({e}); using dense order.", file=sys.stderr)

    return retrieved[:k]


def pretty_print_results(results: list[dict]) -> None:
    """Print retrieved chunks in a readable terminal format."""
    if not results:
        print("\n[retrieval] No results found. Make sure you've ingested a PDF first.")
        return

    print(f"\n{'═' * 70}")
    print(f"  Retrieved {len(results)} chunk(s)")
    print(f"{'═' * 70}")

    for r in results:
        print(f"\n  Rank #{r['rank']}  |  Score: {r['score']:.4f}  "
              f"|  Source: {r['source']}  |  Page: {r['page']}")
        print(f"  {'─' * 64}")
        # Word-wrap the chunk text at 66 chars for readability
        words = r["text"].split()
        line, lines = [], []
        for word in words:
            if sum(len(w) + 1 for w in line) + len(word) > 66:
                lines.append("  " + " ".join(line))
                line = [word]
            else:
                line.append(word)
        if line:
            lines.append("  " + " ".join(line))
        print("\n".join(lines))

    print(f"\n{'═' * 70}\n")
