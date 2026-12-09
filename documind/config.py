from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    chunk_size: int = 900
    chunk_overlap: int = 150
    fetch_k: int = 24          # candidates taken from each retriever before fusion
    top_k: int = 5             # chunks finally given to the LLM
    temperature: float = 0.1
    persist_dir: Path = Path(".chroma")
    collection: str = "documind"


SETTINGS = Settings()
