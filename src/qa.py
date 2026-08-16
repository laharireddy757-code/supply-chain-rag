"""
Stage 7 - the instruction given to GPT-4o, plus Stage 8's citation display.
"""

from src.retrieval import retrieve
from src.llm import chat

SYSTEM_PROMPT = """You are a procurement assistant for a supply chain team. You answer \
questions using ONLY the context provided below, which is pulled from two documents: \
a quarterly Supply Chain Performance Review and a Procurement Policy Handbook.

Rules you must follow:
1. Answer only from the provided context. Do not use outside knowledge of how \
procurement "usually" works, even if you know it.
2. If the context does not contain enough information to answer, say so plainly \
instead of guessing.
3. When an answer requires combining a figure from the review with a rule from the \
handbook, state all three things explicitly: the figure, the clause it triggers, and \
the resulting action. Do not summarise this into one vague sentence.
4. Every claim you make should be traceable to a specific chunk in the context. If you \
are not sure which chunk supports something, leave it out.
"""


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {i} - {c['file_name']}, page {c['page']}]\n{c['text']}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    context = build_context(chunks)
    return f"""Context:
{context}

Question: {question}

Answer the question using only the context above. If you reference a specific figure \
or clause, mention which source number it came from."""


def answer_question(question: str, mode: str = "balanced", top_k: int = 6) -> dict:
    chunks = retrieve(question, mode=mode, top_k=top_k)

    if not chunks:
        return {
            "answer": "I couldn't find anything relevant in the indexed documents.",
            "sources": [],
        }

    user_prompt = build_user_prompt(question, chunks)
    answer = chat(SYSTEM_PROMPT, user_prompt)

    sources = [
        {"file_name": c["file_name"], "page": c["page"], "doc_type": c["doc_type"]}
        for c in chunks
    ]
    return {"answer": answer, "sources": sources, "chunks": chunks}


def group_sources_by_doc(sources: list[dict]) -> dict:
    """Stage 9's 'group source list by document' interface touch."""
    grouped = {}
    for s in sources:
        key = s["file_name"]
        grouped.setdefault(key, [])
        if s["page"] not in grouped[key]:
            grouped[key].append(s["page"])
    for key in grouped:
        grouped[key].sort()
    return grouped
