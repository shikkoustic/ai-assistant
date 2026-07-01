"""
ingestion/pdf_loader.py
-----------------------
Extracts raw text from a PDF file using pdfplumber.
Returns a list of (page_number, text) tuples so downstream
chunking can preserve page-level provenance.
"""

import pdfplumber
from pathlib import Path


def extract_text_from_pdf(pdf_path: str, source_name: str | None = None) -> list[dict]:
    """
    Extract text from every page of a PDF.

    Args:
        pdf_path:    Absolute or relative path to the PDF file.
        source_name: Name to record as the chunk 'source' (defaults to the
                      path's basename). Useful when the on-disk path is a
                      temp file but the original filename should be shown.

    Returns:
        A list of dicts, one per page:
            {
                "page": int,        # 1-indexed page number
                "text": str,        # extracted text for that page
                "source": str,      # original filename (basename)
            }
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    source_name = source_name or pdf_path.name
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():          # skip blank / image-only pages
                pages.append({
                    "page": i,
                    "text": text.strip(),
                    "source": source_name,
                })

    if not pages:
        raise ValueError(
            f"No extractable text found in '{source_name}'. "
            "The PDF may be scanned/image-based."
        )

    print(f"[pdf_loader] Extracted text from {len(pages)} pages of '{source_name}'")
    return pages
