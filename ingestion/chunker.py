"""
ingestion/chunker.py
--------------------
Splits raw page text into overlapping chunks suitable for embedding.

Uses LangChain's RecursiveCharacterTextSplitter which tries to break
on paragraphs → sentences → words in that order, so chunks stay
semantically coherent.

Chunk size / overlap are expressed in *characters* here.
all-MiniLM-L6-v2 has a 256-wordpiece limit, but ~500 chars ≈ ~100-120
tokens for typical prose — well within that window and matches the
"~500 token" intent in the brief (LangChain's splitter counts chars
not tokens, so this is the right knob to turn).
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── tuneable constants ────────────────────────────────────────────────────────
CHUNK_SIZE    = 500   # characters (≈ 100-120 subword tokens for English prose)
CHUNK_OVERLAP = 50    # characters of overlap between consecutive chunks
# ─────────────────────────────────────────────────────────────────────────────


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Take a list of page dicts (from pdf_loader) and return a flat list
    of chunk dicts ready for embedding.

    Args:
        pages: Output of extract_text_from_pdf — list of
               {"page": int, "text": str, "source": str}

    Returns:
        List of dicts:
            {
                "chunk_index": int,   # global 0-based index across all chunks
                "text":        str,   # chunk text
                "source":      str,   # original PDF filename
                "page":        int,   # page this chunk came from
            }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    global_index = 0

    for page_dict in pages:
        page_chunks = splitter.split_text(page_dict["text"])

        for chunk_text in page_chunks:
            if chunk_text.strip():
                chunks.append({
                    "chunk_index": global_index,
                    "text":        chunk_text.strip(),
                    "source":      page_dict["source"],
                    "page":        page_dict["page"],
                })
                global_index += 1

    print(
        f"[chunker] Produced {len(chunks)} chunks from {len(pages)} pages "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return chunks
