"""
tests/test_web_fallback.py
----------------------------
Covers the web-fallback chunk-ID collision bug: two distinct queries
sharing the same 60-char prefix used to produce the same Chroma source
name (and therefore the same chunk IDs), silently overwriting each
other's ingested content.
"""

import agent.web_fallback as wf


def test_ingest_web_context_no_id_collision_for_shared_prefix(monkeypatch):
    captured = []
    monkeypatch.setattr(wf, "embed_chunks", lambda chunks: chunks)
    monkeypatch.setattr(wf, "upsert_chunks", lambda chunks: captured.append(chunks))

    long_prefix = "explain the fundamental differences between supervised and unsupervised "
    query_a = long_prefix + "learning in classification tasks"
    query_b = long_prefix + "learning in regression tasks"
    assert query_a[:60] == query_b[:60]   # sanity: genuinely shares the truncated prefix

    pages = [{"title": "Title", "url": "https://example.com/a", "text": "some full page text"}]

    wf.ingest_web_context(query_a, pages)
    wf.ingest_web_context(query_b, pages)

    assert len(captured) == 2
    source_a = captured[0][0]["source"]
    source_b = captured[1][0]["source"]
    assert source_a != source_b
