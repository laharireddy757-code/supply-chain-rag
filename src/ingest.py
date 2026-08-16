"""
Runs Stages 2-5 end to end: read the PDFs in data/, chunk them, embed the
chunks, and write them into the persistent Chroma collection.

Run directly for a quick CLI rebuild:
    python -m src.ingest
"""

from src.pdf_utils import extract_all
from src.chunking import chunk_pages
from src.llm import embed_texts
from src.vector_store import clear_collection, upsert_chunks, count
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, DOC_TYPE_MAP


def run_ingest(data_dir: str = DATA_DIR, rebuild: bool = True) -> dict:
    """Returns a small report dict - handy for both the CLI and the API."""
    pages = extract_all(data_dir)
    if not pages:
        raise ValueError(f"No readable PDFs found in {data_dir}/")

    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP, DOC_TYPE_MAP)

    collection = clear_collection() if rebuild else None

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    upsert_chunks(chunks, embeddings, collection)

    per_file = {}
    for c in chunks:
        per_file[c["file_name"]] = per_file.get(c["file_name"], 0) + 1

    return {
        "files_indexed": sorted(per_file.keys()),
        "chunks_per_file": per_file,
        "total_chunks": len(chunks),
        "chunk_count_in_store": count(),
    }


if __name__ == "__main__":
    report = run_ingest()
    print(f"Indexed {report['total_chunks']} chunks from {len(report['files_indexed'])} file(s)")
    for fname, n in report["chunks_per_file"].items():
        print(f"  {fname}: {n} chunks")
    print(f"Chunks now in Chroma: {report['chunk_count_in_store']}")
