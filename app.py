"""
Stage 9 - minimal Streamlit interface: upload PDFs, index them, ask
questions, see answers with sources grouped by document.

Run with:
    streamlit run app.py
"""

import os
import streamlit as st

from src.ingest import run_ingest
from src.qa import answer_question, group_sources_by_doc
from src.vector_store import count
from src.config import DATA_DIR

st.set_page_config(page_title="Supply Chain RAG", layout="wide")
st.title("Supply Chain Document Assistant")
st.caption("Ask questions across the performance review and the procurement policy handbook.")

os.makedirs(DATA_DIR, exist_ok=True)

if "indexed" not in st.session_state:
    st.session_state.indexed = count() > 0
if "history" not in st.session_state:
    st.session_state.history = []

# --- sidebar: upload + index ---
with st.sidebar:
    st.header("1. Documents")
    uploaded = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            with open(os.path.join(DATA_DIR, f.name), "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to {DATA_DIR}/")

    existing = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    st.write(f"Files currently in `{DATA_DIR}/`: {len(existing)}")
    for f in existing:
        st.write(f"- {f}")

    if st.button("Index documents", type="primary", disabled=len(existing) == 0):
        with st.spinner("Reading, chunking, and embedding..."):
            try:
                report = run_ingest()
                st.session_state.indexed = True
                st.success(
                    f"Indexed {report['total_chunks']} chunks from "
                    f"{len(report['files_indexed'])} file(s)."
                )
                for fname, n in report["chunks_per_file"].items():
                    st.write(f"  {fname}: {n} chunks")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    st.divider()
    st.caption("Retrieval mode")
    mode = st.radio(
        "How chunks are fetched", ["balanced", "plain"],
        help="balanced pulls a minimum number of chunks from each document; "
             "plain just takes the top-k closest matches overall.",
        label_visibility="collapsed",
    )

# --- main: ask ---
st.header("2. Ask a question")

if not st.session_state.indexed:
    st.info("Upload and index at least one PDF before asking a question.")
else:
    question = st.text_input("Your question")
    if st.button("Ask") and question.strip():
        with st.spinner("Retrieving context and generating an answer..."):
            try:
                result = answer_question(question, mode=mode)
                st.session_state.history.append({"question": question, **result})
            except Exception as e:
                st.error(f"Something went wrong: {e}")

    for item in reversed(st.session_state.history):
        st.markdown(f"**Q: {item['question']}**")
        st.write(item["answer"])

        grouped = group_sources_by_doc(item["sources"])
        with st.expander(f"Sources ({len(item['sources'])} chunks from {len(grouped)} document(s))"):
            for fname, pages in grouped.items():
                st.write(f"**{fname}** — pages: {', '.join(str(p) for p in pages)}")
        st.divider()
