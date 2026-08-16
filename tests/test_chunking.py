"""
Not exhaustive, just enough to catch the obvious ways the splitter could
break (empty input, a clause getting orphaned from its heading, overlap
actually happening).
"""

from src.chunking import chunk_text, chunk_pages


def test_short_text_returns_single_chunk():
    text = "This is a short paragraph that fits in one chunk easily."
    chunks = chunk_text(text, chunk_size=1000, overlap=150)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_empty_text_returns_no_chunks():
    assert chunk_text("", chunk_size=1000, overlap=150) == []


def test_long_text_produces_multiple_chunks():
    paragraph = "Late deliveries trigger a debit note. " * 60  # ~2280 chars
    chunks = chunk_text(paragraph, chunk_size=1000, overlap=150)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 1200  # allow a little slack for overlap prepend


def test_overlap_repeats_tail_of_previous_chunk():
    paragraph = "Sentence number %d fills space. " % 0
    text = " ".join(f"Sentence number {i} fills space." for i in range(120))
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) > 1
    # the start of chunk 2 should contain the tail of chunk 1
    tail_of_first = chunks[0][-50:]
    assert tail_of_first in chunks[1] or tail_of_first[:20] in chunks[1]


def test_clause_stays_attached_to_its_heading():
    # mimics the guide's warning about penalty clauses separating from
    # their trigger condition
    text = (
        "3.2 Late Delivery Penalty\n\n"
        "If on-time delivery falls below 90% in any quarter, a debit note "
        "equal to 2% of the quarterly invoice value is raised against the "
        "supplier."
    )
    chunks = chunk_text(text, chunk_size=1000, overlap=150)
    assert any("3.2 Late Delivery Penalty" in c and "debit note" in c for c in chunks)


def test_chunk_pages_keeps_file_and_page_metadata():
    pages = [
        {"file_name": "policy.pdf", "page": 4, "text": "Some policy text here."},
        {"file_name": "review.pdf", "page": 9, "text": "Some review text here."},
    ]
    doc_type_map = {"policy.pdf": "policy", "review.pdf": "review"}
    chunks = chunk_pages(pages, chunk_size=1000, overlap=150, doc_type_map=doc_type_map)

    assert len(chunks) == 2
    policy_chunk = next(c for c in chunks if c["file_name"] == "policy.pdf")
    assert policy_chunk["page"] == 4
    assert policy_chunk["doc_type"] == "policy"


def test_unmapped_file_falls_back_to_unknown_doc_type():
    pages = [{"file_name": "mystery.pdf", "page": 1, "text": "Text."}]
    chunks = chunk_pages(pages, doc_type_map={})
    assert chunks[0]["doc_type"] == "unknown"
