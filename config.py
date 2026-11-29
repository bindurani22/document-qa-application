from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DIR_PATH = BASE_DIR / "data"
CHROMA_PATH = "chroma_db"

COLLECTION_NAME = "RAG"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"

CHUNK_SIZE = 1000
CHUNK_OVERLAP =200
TOP_K = 3

DEBUG = True