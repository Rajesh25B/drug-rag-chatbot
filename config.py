"""
config.py
Centralized configuration using pydantic-settings.
All parameters are loaded from environment variables or .env file.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
from sentence_tran

class Settings(BaseSettings):
    # Groq LLM
    groq_api_key: str = "key"
    groq_model: str = "llama-3.1-8b-instant"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 1024

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "drug_info"

    # Chunking
    chunk_size: int = 600
    chunk_overlap: int = 100

    # Retrieval
    retriever_k: int = 4
    retriever_search_type: str = "mmr"   # mmr for diverse results

    # Data
    data_path: str = "./data/MID.xlsx"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
