"""
Stage 10 (bonus) - three endpoints so an interface doesn't have to embed,
chunk, or call the model directly. Run with:

    uvicorn api:app --reload

Then check http://127.0.0.1:8000/docs to test each endpoint before wiring
a frontend to it.
"""

import os
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from src.ingest import run_ingest
from src.qa import answer_question
from src.vector_store import count
from src.config import DATA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, CHAT_MODEL

app = FastAPI(title="Supply Chain RAG API")


class AskRequest(BaseModel):
    question: str
    top_k: int = 6
    mode: str = "balanced"


@app.post("/index")
async def index_documents(files: list[UploadFile] = File(...)):
    os.makedirs(DATA_DIR, exist_ok=True)
    saved = []
    for f in files:
        dest = os.path.join(DATA_DIR, f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(f.filename)

    report = run_ingest()
    return {
        "files_uploaded": saved,
        "files_indexed": report["files_indexed"],
        "chunks_per_file": report["chunks_per_file"],
        "total_chunks": report["total_chunks"],
    }


@app.post("/ask")
async def ask(req: AskRequest):
    result = answer_question(req.question, mode=req.mode, top_k=req.top_k)
    return {"answer": result["answer"], "sources": result["sources"]}


@app.get("/stats")
async def stats():
    return {
        "collection_name": COLLECTION_NAME,
        "chunk_count": count(),
        "embedding_model": EMBEDDING_MODEL,
        "chat_model": CHAT_MODEL,
    }
