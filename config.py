"""Runtime configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    def __init__(self) -> None:
        # storage
        self.data_dir = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
        self.db_dir = Path(os.getenv("CHROMA_DIR", BASE_DIR / "chroma_db"))
        self.log_dir = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))
        self.collection = os.getenv("COLLECTION_NAME", "ps7_docs")
        # embeddings run locally through ChromaDB; answer generation is hosted
        self.embed_model = os.getenv("EMBED_MODEL", "ChromaDB DefaultEmbeddingFunction")
        self.llm_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.llm_timeout = float(os.getenv("LLM_TIMEOUT", "90"))
        # retrieval / grounding
        self.top_k = int(os.getenv("TOP_K", "4"))
        self.min_similarity = float(os.getenv("MIN_SIMILARITY", "0.25"))
        self.lexical_weight = float(os.getenv("LEXICAL_WEIGHT", "0.12"))
        self.lexical_weight = float(os.getenv("LEXICAL_WEIGHT", "0.12"))
        self.chunk_words = int(os.getenv("CHUNK_WORDS", "110"))
        # behaviour
        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "20"))
        self.log_queries = _flag("LOG_QUERIES", "0")
        self.admin_api_key = os.getenv("ADMIN_API_KEY", "").strip()
        self.max_question_chars = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
        self.warmup = _flag("WARMUP", "1")


settings = Settings()
