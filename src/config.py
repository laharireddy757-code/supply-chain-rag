import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DATA_DIR = "data"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "supply_chain_docs"

EMBEDDING_MODEL =  "gemini-embedding-001"
CHAT_MODEL = "gemini-3.6-flash"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# maps file names in data/ to a simple doc_type tag used for cross-document
# retrieval checks (Stage 5/6). Adjust the file names here to match whatever
# the two PDFs are actually called on disk.
DOC_TYPE_MAP = {
    "82a9bca8-15b4-4fd7-ba50-fdb82add3c07 (1).pdf": "review",
    "64b4c8ea-6339-40ce-9da5-c6ee503cd25b (1).pdf": "policy",
}

TOP_K = 6
TEMPERATURE = 0.2
