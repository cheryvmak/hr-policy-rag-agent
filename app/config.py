

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 800
    llm_max_retries: int = 3

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    #  Vector store
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "documents"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval / guardrails
    top_k: int = 3
    max_distance_threshold: float = 0.8  # cosine distance; lower = stricter
    retrieval_score_margin: float = 0.15

    # Ingestion
    documents_dir: str = "./documents"

    # App
    log_level: str = "INFO"


settings = Settings()
