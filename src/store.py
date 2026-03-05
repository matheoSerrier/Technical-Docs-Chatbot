from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss


def save_index(index: faiss.Index, metadata: list[dict[str, Any]], index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with (index_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_index(index_dir: Path) -> tuple[faiss.Index, list[dict[str, Any]]]:
    index_path = index_dir / "faiss.index"
    meta_path = index_dir / "meta.json"
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "Index missing. Build it first with `python -m src.ingest`."
        )

    index = faiss.read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def index_exists(index_dir: Path) -> bool:
    return (index_dir / "faiss.index").exists() and (index_dir / "meta.json").exists()
