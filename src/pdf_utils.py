"""
Reads PDFs page by page and keeps track of where every bit of text came from.
Stage 2 of the guide - the whole point is that nothing downstream ever loses
the (file_name, page_number) pair, so citations stay honest all the way to
the final answer.
"""

import os
from pypdf import PdfReader


def extract_pages(pdf_path: str) -> list[dict]:
    """Return one dict per page: {file_name, page, text}. Pages with no
    extractable text are skipped (scanned pages with no OCR, blank pages)."""
    file_name = os.path.basename(pdf_path)
    reader = PdfReader(pdf_path)

    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if not text:
            continue
        pages.append({
            "file_name": file_name,
            "page": i,
            "text": text,
        })
    return pages


def extract_all(data_dir: str) -> list[dict]:
    """Run extract_pages over every PDF in a folder."""
    all_pages = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(data_dir, fname)
        pages = extract_pages(path)
        all_pages.extend(pages)
    return all_pages


if __name__ == "__main__":
    # quick sanity check - matches the Stage 2 checkpoint in the guide
    pages = extract_all("data")
    by_file = {}
    for p in pages:
        by_file.setdefault(p["file_name"], []).append(p)

    for fname, pgs in by_file.items():
        print(f"{fname}: {len(pgs)} pages with text")
        print(pgs[0]["text"][:300])
        print("---")
