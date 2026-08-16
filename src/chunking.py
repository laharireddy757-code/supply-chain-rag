"""
Stage 3 - recursive character splitting.

The idea: try to cut on the "biggest" separator first (paragraph breaks).
If a piece is still too long, fall back to the next separator (line breaks),
then sentences, then just characters as a last resort. This keeps chunks
from slicing a sentence in half unless there's genuinely no better option.

Overlap repeats the tail of one chunk at the start of the next, so a clause
that happens to sit on a boundary still shows up complete somewhere.
"""

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on_separator(text: str, sep: str) -> list[str]:
    if sep == "":
        return list(text)
    return text.split(sep)


def _recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0]
    remaining_seps = separators[1:]
    pieces = _split_on_separator(text, sep)

    # rebuild pieces into chunks close to chunk_size, splitting further
    # only the pieces that are still too big
    chunks = []
    current = ""
    for piece in pieces:
        candidate = current + (sep if current else "") + piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                if remaining_seps:
                    chunks.extend(_recursive_split(piece, chunk_size, remaining_seps))
                    current = ""
                else:
                    chunks.append(piece)
                    current = ""
            else:
                current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150,
               separators: list[str] = None) -> list[str]:
    """Split text into overlapping chunks of roughly chunk_size characters."""
    if separators is None:
        separators = DEFAULT_SEPARATORS

    raw_chunks = _recursive_split(text.strip(), chunk_size, separators)

    if overlap <= 0 or len(raw_chunks) <= 1:
        return [c.strip() for c in raw_chunks if c.strip()]

    overlapped = []
    for i, c in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(c)
        else:
            tail = raw_chunks[i - 1][-overlap:]
            overlapped.append(tail + c)
    return [c.strip() for c in overlapped if c.strip()]


def chunk_pages(pages: list[dict], chunk_size: int = 1000, overlap: int = 150,
                 doc_type_map: dict = None) -> list[dict]:
    """
    Turn extracted pages into chunk records that still carry file_name,
    page, and a doc_type tag (review / policy) so retrieval can later check
    it's pulling from both documents.

    doc_type_map maps a file_name -> doc_type string. Anything not in the
    map falls back to "unknown" rather than crashing.
    """
    doc_type_map = doc_type_map or {}
    chunks = []
    counter = 0
    for page in pages:
        pieces = chunk_text(page["text"], chunk_size, overlap)
        for piece in pieces:
            chunks.append({
                "id": f"{page['file_name']}-p{page['page']}-c{counter}",
                "text": piece,
                "file_name": page["file_name"],
                "page": page["page"],
                "doc_type": doc_type_map.get(page["file_name"], "unknown"),
            })
            counter += 1
    return chunks
