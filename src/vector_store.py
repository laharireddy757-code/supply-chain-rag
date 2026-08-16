"""
Stage 5 - one persistent Chroma collection for both documents.

Both documents live in the same collection on purpose (see the guide -
two collections would make cross-document retrieval impossible). Chunk ids
are stable (file-page-index), so re-running ingest overwrites instead of
duplicating.
"""

import chromadb
from src.config import PERSIST_DIR, COLLECTION_NAME


def get_client():
    return chromadb.PersistentClient(path=PERSIST_DIR)


def get_collection(client=None):
    client = client or get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def clear_collection(client=None):
    client = client or get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection didn't exist yet, nothing to clear
    return get_collection(client)


def upsert_chunks(chunks: list[dict], embeddings: list[list[float]], collection=None):
    collection = collection or get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {"file_name": c["file_name"], "page": c["page"], "doc_type": c["doc_type"]}
            for c in chunks
        ],
    )


def count(collection=None) -> int:
    collection = collection or get_collection()
    return collection.count()
