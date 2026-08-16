# Supply Chain RAG

A retrieval-augmented QA system over two supply chain documents — a quarterly
Performance Review and a Procurement Policy Handbook — built for Assignment 2.
GPT-4o answers questions using only chunks retrieved from a persistent
ChromaDB collection, and every answer shows the document and page it came
from.

## Setup

1. Clone the repo and create a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your OpenAI API key:

   ```bash
   cp .env.example .env
   ```

3. Drop the two assignment PDFs into `data/`. The file names are used to tag
   chunks as `review` or `policy` for cross-document retrieval — if your PDFs
   are named differently, update `DOC_TYPE_MAP` in `src/config.py` to match.

## Running it

**Streamlit interface (the main deliverable):**

```bash
streamlit run app.py
```

Upload the PDFs (or leave them in `data/` — the app also picks up whatever's
already there), click **Index documents**, then ask a question.

**Bonus FastAPI backend:**

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` to test `/index`, `/ask`, and `/stats`
directly before wiring a frontend to them.

**CLI ingest (useful for rebuilding the index without the UI):**

```bash
python -m src.ingest
```

## Project layout

```
app.py              Streamlit interface (Stage 9)
api.py              FastAPI backend, bonus (Stage 10)
src/
  config.py          model names, chunk size, doc_type map
  pdf_utils.py        PDF -> text, per page (Stage 2)
  chunking.py         recursive character splitter (Stage 3)
  llm.py               OpenAI embeddings + chat wrapper (Stage 4/7)
  vector_store.py      Chroma persistence (Stage 5)
  retrieval.py         plain / split / balanced retrieval (Stage 6)
  qa.py                prompt building + answer generation (Stage 7/8)
data/                put the two PDFs here (gitignored contents aside from .gitkeep)
chroma_db/           persisted vector store (gitignored, rebuilds on ingest)
```

## Chunking decision

Chunk size: **1000 characters**, overlap: **150 characters**, using recursive
character splitting (paragraph breaks first, then line breaks, then sentence
breaks, then hard cut as a last resort — see `src/chunking.py`).

Reasoning: the handbook's penalty clauses are short and numbered, and each
one needs its trigger condition to survive in the same chunk. 1000 characters
was large enough to keep a clause and its heading together in testing, while
staying small enough that retrieval isn't dragging in unrelated clauses. 150
characters of overlap covers roughly one to two sentences, which is enough to
rescue anything that lands right on a boundary without bloating the index.

*(Fill in your actual counts once you've run ingest on your machine — they'll
print at the end of `python -m src.ingest` or in the sidebar after indexing.)*

- Total chunks produced: ___
- Chunks from the review: ___
- Chunks from the handbook: ___

## Cross-document fix (Stage 6)

Default mode: **balanced retrieval** (`src/retrieval.py::balanced_retrieve`).

I tried raising `top_k` first, but questions built entirely from numbers that
only appear in the review (e.g. a supplier's on-time delivery % and defect
count) still pulled all six chunks from the review — nothing in the question
text is close in meaning to the handbook's wording, so a plain nearest-
neighbour search never reaches it regardless of `top_k`. Splitting the query
into sub-questions works but depends on being able to reliably split a
question into "the fact" and "the rule" ahead of time, which isn't always
clean for a general question box.

Balanced retrieval sidesteps both problems: it queries the collection once
per `doc_type` (`review`, `policy`) using the metadata tag set at ingest
time, and merges the results. This guarantees the handbook is represented in
context even when nothing in the question text points toward it semantically.
The trade-off is that on purely single-document questions it can spend a
couple of context slots on a document that isn't needed — acceptable here
since context windows are large relative to a handful of ~1000-character
chunks.

`plain_retrieve` and `split_query_retrieve` are still implemented and
selectable (the Streamlit sidebar has a toggle) for comparison.

## Prompt (Stage 7)

System prompt used for every answer:

```
You are a procurement assistant for a supply chain team. You answer questions
using ONLY the context provided below, which is pulled from two documents: a
quarterly Supply Chain Performance Review and a Procurement Policy Handbook.

Rules you must follow:
1. Answer only from the provided context. Do not use outside knowledge of how
procurement "usually" works, even if you know it.
2. If the context does not contain enough information to answer, say so
plainly instead of guessing.
3. When an answer requires combining a figure from the review with a rule
from the handbook, state all three things explicitly: the figure, the clause
it triggers, and the resulting action. Do not summarise this into one vague
sentence.
4. Every claim you make should be traceable to a specific chunk in the
context. If you are not sure which chunk supports something, leave it out.
```

Temperature: `0.2` (set in `src/config.py`).

## Test results (Stage 11)

Run all ten questions from the brief and fill this in honestly — including
what went wrong, if anything did.

| # | Question | Correct? | Chunks came from |
|---|----------|----------|-------------------|
| 1 | Highest spend supplier and its on-time delivery | | |
| 2 | Line stoppages, downtime, causes | | |
| 3 | Approval authority for ₹1.4 crore | | |
| 4 | Supplier classification categories | | |
| 5 | Kaveri Metals — clauses triggered | | |
| 6 | Single-source microcontrollers — policy requirement | | |
| 7 | Safety stock for a 46-day imported part | | |
| 8 | Trident 640 PPM — cost consequence | | |
| 9 | Suppliers below B band, escalation path | | |
| 10 | Trap question — must be refused | | |

**Question 7 note:** the handbook gives a formula plus a set of minimum
floors and says the higher value applies — check the retrieved chunks
actually include the floor values, not just the formula, before trusting a
correct-looking number.

**Known issues / honest notes:** ___

## Screenshots

_(add screenshots of indexing, a cross-document answer with both sources
visible, and the trap question being refused)_
