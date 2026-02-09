"""Configuration settings management."""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OPENROUTER = "openrouter"
    VERTEX_AI = "vertexai"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM Provider Selection
    llm_provider: LLMProvider = LLMProvider.OPENROUTER

    # OpenRouter API Configuration
    openrouter_api_key: Optional[str] = None
    openrouter_model: str = "google/gemini-2.5-flash"
    embedding_model: str = "google/gemini-embedding-001"

    # Vertex AI Configuration
    google_api_key: Optional[str] = None
    google_cloud_project: Optional[str] = None
    google_cloud_location: str = "us-central1"
    vertex_ai_model: str = "gemini-2.5-flash"
    vertex_ai_embedding_model: str = "gemini-embedding-001"

    # Vector Store Configuration
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "ng12_guidelines"

    # Data Files
    patients_file: str = "./data/patients.json"
    pdf_path: str = "./data/suspected-cancer-recognition-and-referral-pdf-1837268071621.pdf"

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    gradio_port: int = 7860
    log_level: str = "INFO"

    @property
    def patients_path(self) -> Path:
        """Return patients file path."""
        return Path(self.patients_file)

    @property
    def pdf_file_path(self) -> Path:
        """Return PDF file path."""
        return Path(self.pdf_path)

    @property
    def chroma_path(self) -> Path:
        """Return ChromaDB persistence path."""
        return Path(self.chroma_persist_dir)


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
