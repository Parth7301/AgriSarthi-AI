"""
AgriSarthi AI — Application Configuration
All values loaded from environment — NO hardcoded agri-domain values.
"""
import os
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

# Resolve .env path relative to this file (backend/.env) so it works
# regardless of which directory you run scripts from.
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
_ENV_FILE = os.path.join(_BACKEND_DIR, ".env")


class Settings(BaseSettings):
    # App
    APP_NAME: str = "AgriSarthi AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # Security — Optional with safe default so ingestion CLI works without full .env
    SECRET_KEY: str = "xc3UqnEtFSXLKip8yFHdmDf4MVmzvg8d6Xy5JlAIEATblcNKdF-M5KTzM5Dol1kZGohKpZWUw4WZE89pLfGVNw"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000"]

    # LLM — Groq — Optional so ingestion CLI works without a key
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_MAX_TOKENS: int = 2048
    GROQ_TEMPERATURE: float = 0.1  # Low temp for factual advisory

    # Fallback LLM
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Vector DB
    VECTOR_DB_TYPE: str = "faiss"  # "faiss" | "pinecone"
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    PINECONE_API_KEY: Optional[str] = None
    PINECONE_INDEX_NAME: Optional[str] = None
    PINECONE_ENVIRONMENT: Optional[str] = None

    # Embeddings
    EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"  # "cpu" | "cuda"
    EMBEDDING_BATCH_SIZE: int = 32

    # Reranker
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    #"BAAI/bge-reranker-v2-m3"
    RERANKER_TOP_K: int = 5

    # CNN Image Model
    CNN_MODEL_PATH: str = "./models/crop_disease_cnn.pt"
    CNN_MODEL_TYPE: str = "efficientnet_b4"  # loaded dynamically
    CNN_CONFIDENCE_THRESHOLD: float = 0.60
    CNN_IMAGE_SIZE: int = 380
    MAX_IMAGES_PER_REQUEST: int = 5
    MAX_IMAGE_SIZE_MB: int = 5

    # Image Quality
    MIN_IMAGE_QUALITY_SCORE: float = 0.40
    MIN_MULTI_IMAGE_AGREEMENT_RATIO: float = 0.70

    # RAG Retrieval
    RAG_PRIMARY_SCORE_THRESHOLD: float = 7.0
    RAG_SECONDARY_SCORE_THRESHOLD: float = 5.0
    RAG_TOP_K_CHUNKS: int = 5
    RAG_LOW_CONFIDENCE_THRESHOLD: float = 0.50

    # Advisory
    MAX_PRODUCTS_PER_RESPONSE: int = 3
    MIN_IDENTIFICATION_CONFIDENCE: float = 0.60
    HARVEST_BUFFER_DAYS: int = 30

    # Database (PostgreSQL)
    DATABASE_URL: str = "postgresql+asyncpg://postgres:7301@localhost:5432/agrisarthi"

    # Redis Cache
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 3600

    # Weather API (for future alerts)
    WEATHER_API_KEY: Optional[str] = None
    WEATHER_API_URL: str = "https://api.openweathermap.org/data/2.5"

    # Knowledge Base
    KB_DOCUMENTS_PATH: str = "./data/knowledge_base"
    KB_CHUNK_SIZE: int = 512
    KB_CHUNK_OVERLAP: int = 64

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",          # ignore unknown env vars silently
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()