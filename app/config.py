"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for models, vector storage, and PDF ingestion."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_title: str = "Book AI Chat Agent"
    books_dir: Path = Path("resources/books")
    data_dir: Path = Path("data")
    chroma_persist_dir: Path = Path("data/chroma")
    chroma_collection: str = "books"
    index_manifest_path: Path = Path("data/index_manifest.json")

    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5

    # Pluggable embedding settings
    embedding_provider: str = "huggingface"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Pluggable vector store settings
    vector_store_backend: str = "chroma"

    # Pluggable LLM settings
    llm_provider: str = "ollama"
    llm_model: str = "llama3.2"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 60.0

    auto_index_on_startup: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
