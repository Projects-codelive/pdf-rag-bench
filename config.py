import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
# print(BASE_DIR)
UPLOAD_DIR = BASE_DIR / "uploads"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma_db"
SQLITE_PATH = STORAGE_DIR / "app.db"
BM25_DIR = STORAGE_DIR / "bm25"
for _dir in (UPLOAD_DIR, STORAGE_DIR, CHROMA_DIR, BM25_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
    "huggingface": "BAAI/bge-small-en-v1.5"
}
LLM_MODELS = {
    "openai": "gpt-4o",
    "ollama": "llama3.2",
    "huggingface": "meta-llama/Llama-3.1-8B-Instruct"
}
RERANKER_MODEL = "BAAI/bge-reranker-base"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
OLLAMA_BASE_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_TOP_K = 5
MAX_CONTENT_LENGTH = 100 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150
MIN_RELEVANCE_SCORE = 0.35
MAX_HISTORY_TURNS = 6
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt", "html", "htm"}
