from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Config:
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    embed_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1500
    chunk_overlap: int = 200
    top_k: int = 5
    data_dir: Path = Path("data/raw")
    index_dir: Path = Path("index")

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3"),
            embed_model=os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            top_k=int(os.getenv("TOP_K", "5")),
            data_dir=Path(os.getenv("DATA_DIR", "data/raw")),
            index_dir=Path(os.getenv("INDEX_DIR", "index")),
        )


def ensure_dirs(config: Config) -> None:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.index_dir.mkdir(parents=True, exist_ok=True)
