"""
Configuration settings for Personal AI Data Lake.
All settings can be overridden via environment variables.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field, model_validator
from typing import Optional


# Determine project root at module level
PROJECT_ROOT = Path(__file__).parent.parent


class Settings(BaseSettings):
    """Application settings with sensible defaults for local-only operation."""
    
    # Embedding model (local HuggingFace)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    
    # Ollama LLM settings
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama2"  # or "mistral", "llama3"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 4096
    
    # Text splitting settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Retrieval settings
    top_k_vectors: int = 5
    top_k_bm25: int = 5
    hybrid_alpha: float = 0.5  # 0 = pure BM25, 1 = pure vector
    
    # Chroma collection name
    collection_name: str = "personal_datalake"
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Project paths - computed after initialization
    project_root: Path = PROJECT_ROOT
    vector_store_path: Path = PROJECT_ROOT / "vector_store"
    bm25_index_path: Path = PROJECT_ROOT / "indexes"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        self.bm25_index_path.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()

