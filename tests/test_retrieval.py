"""
tests/test_retrieval.py
-------------------------
Covers the empty-collection guard in retrieval/query.py — previously
n_results=min(k, collection.count()) could pass n_results=0 to Chroma
on a fresh/empty collection.
"""

import chromadb

import retrieval.query as query_mod
from retrieval.query import retrieve


def test_retrieve_returns_empty_list_on_empty_collection(monkeypatch):
    empty_collection = chromadb.EphemeralClient().create_collection(
        "test_empty_collection", metadata={"hnsw:space": "cosine"}
    )
    monkeypatch.setattr(query_mod, "get_collection", lambda: empty_collection)

    # Should return [] without ever calling Chroma's query() (which rejects n_results=0)
    result = retrieve("anything", k=4)
    assert result == []
