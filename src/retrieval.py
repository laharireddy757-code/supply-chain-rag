"""
Stage 6 - retrieval, and the cross-document problem.

I went with the "fixed share per document" fix as the default. Raising
top_k alone still let one-sided questions (e.g. "Kaveri Metals had 88.1%
on-time delivery and 1,150 defects per million - which clauses does this
trigger?") come back with all six chunks from the review, because
everything in the question is a number that only appears there. Forcing a
minimum number of chunks from each doc_type is the only one of the three
fixes that guarantees the handbook shows up for that kind of question.

All three fixes from the guide are implemented below so they can be
compared - see plain_retrieve / split_query_retrieve / balanced_retrieve.
"""

from src.llm import embed_query
from src.vector_store import get_collection
from src.config import TOP_K


def _query(collection, embedding, n_results, where=None):
    kwargs = {"query_embeddings": [embedding], "n_results": n_results}
    if where:
        kwargs["where"] = where
    return collection.query(**kwargs)


def _to_chunk_dicts(result) -> list[dict]:
    chunks = []
    if not result["ids"] or not result["ids"][0]:
        return chunks
    for i in range(len(result["ids"][0])):
        meta = result["metadatas"][0][i]
        chunks.append({
            "text": result["documents"][0][i],
            "file_name": meta["file_name"],
            "page": meta["page"],
            "doc_type": meta["doc_type"],
            "distance": result["distances"][0][i] if result.get("distances") else None,
        })
    return chunks


def plain_retrieve(question: str, top_k: int = TOP_K, collection=None) -> list[dict]:
    """Fix 1: just raise top_k and hope the weaker document sneaks in."""
    collection = collection or get_collection()
    embedding = embed_query(question)
    result = _query(collection, embedding, top_k)
    return _to_chunk_dicts(result)


def split_query_retrieve(question: str, sub_queries: list[str], k_each: int = 4,
                          collection=None) -> list[dict]:
    """Fix 2: search once per sub-question, then merge and de-duplicate.

    Useful when you can reliably split a question into "the fact" and "the
    rule" ahead of time, e.g. by prompting the model to break it up first.
    """
    collection = collection or get_collection()
    seen_ids = set()
    merged = []
    for sq in sub_queries:
        embedding = embed_query(sq)
        result = _query(collection, embedding, k_each)
        for c in _to_chunk_dicts(result):
            key = (c["file_name"], c["page"], c["text"][:50])
            if key not in seen_ids:
                seen_ids.add(key)
                merged.append(c)
    return merged


def balanced_retrieve(question: str, per_doc_type: int = 3, doc_types=("review", "policy"),
                       collection=None) -> list[dict]:
    """Fix 3 (default): guarantee a minimum number of chunks from each
    document type by filtering on the doc_type metadata field and querying
    each one separately, then merging."""
    collection = collection or get_collection()
    embedding = embed_query(question)

    merged = []
    for dt in doc_types:
        result = _query(collection, embedding, per_doc_type, where={"doc_type": dt})
        merged.extend(_to_chunk_dicts(result))

    merged.sort(key=lambda c: c["distance"] if c["distance"] is not None else 1.0)
    return merged


def retrieve(question: str, mode: str = "balanced", top_k: int = TOP_K,
             collection=None) -> list[dict]:
    """Single entry point used by the app/API. mode is one of
    "plain", "balanced" (default). split_query_retrieve is called directly
    from qa.py since it needs the sub-queries generated first."""
    collection = collection or get_collection()
    if mode == "plain":
        return plain_retrieve(question, top_k, collection)
    return balanced_retrieve(question, per_doc_type=max(2, top_k // 2), collection=collection)
