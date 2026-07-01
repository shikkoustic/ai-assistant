"""
tests/test_ingestion.py
------------------------
Covers the PDF → pages → chunks pipeline, including the source_name
override added so api/server.py can reuse extract_text_from_pdf instead
of re-implementing pdfplumber extraction inline.
"""

import pytest

from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker import chunk_pages


def test_extract_and_chunk_roundtrip(sample_pdf):
    pages = extract_text_from_pdf(str(sample_pdf))
    assert len(pages) == 2
    assert all(p["source"] == sample_pdf.name for p in pages)
    assert all(p["text"].strip() for p in pages)

    chunks = chunk_pages(pages)
    assert len(chunks) > 0
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c["text"].strip() for c in chunks)
    assert all(c["source"] == sample_pdf.name for c in chunks)


def test_extract_text_from_pdf_source_name_override(sample_pdf):
    pages = extract_text_from_pdf(str(sample_pdf), source_name="my_notes.pdf")
    assert all(p["source"] == "my_notes.pdf" for p in pages)


def test_extract_text_from_pdf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf(str(tmp_path / "does_not_exist.pdf"))
