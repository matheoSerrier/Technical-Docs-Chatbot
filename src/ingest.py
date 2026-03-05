from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .chunking import chunk_text
from .config import Config, ensure_dirs
from .store import save_index

ALLOWED_EXTENSIONS = {".md", ".txt", ".html", ".htm"}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self._ignored_depth > 0:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._ignored_depth > 0:
            return
        txt = data.strip()
        if txt:
            self.parts.append(txt)


def _extract_text(file_path: Path) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    if file_path.suffix.lower() in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        return "\n".join(parser.parts)
    return raw


def _find_heading_before(text: str, char_pos: int) -> str | None:
    lines = text[:char_pos].splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None
    return None


def _scan_documents(data_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )


def build_index(config: Config) -> dict[str, Any]:
    ensure_dirs(config)
    docs = _scan_documents(config.data_dir)
    if not docs:
        raise FileNotFoundError(
            f"Aucun fichier .md/.txt/.html/.htm trouve dans {config.data_dir}."
        )

    model = SentenceTransformer(config.embed_model)

    chunk_records: list[dict[str, Any]] = []
    texts_for_embeddings: list[str] = []

    for file_path in docs:
        raw = _extract_text(file_path)
        chunks = chunk_text(raw, config.chunk_size, config.chunk_overlap)

        rel_path = str(file_path.relative_to(config.data_dir.parent)).replace("\\", "/")

        for i, chunk in enumerate(chunks):
            title = _find_heading_before(raw, chunk["start"])
            record = {
                "source_path": rel_path,
                "chunk_id": i,
                "text": chunk["text"],
                "start_char": chunk["start"],
                "end_char": chunk["end"],
                "title": title,
            }
            chunk_records.append(record)
            texts_for_embeddings.append(chunk["text"])

    if not texts_for_embeddings:
        raise RuntimeError("Aucun chunk exploitable n'a ete cree.")

    vectors = model.encode(
        texts_for_embeddings,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    save_index(index, chunk_records, config.index_dir)

    summary = {
        "documents": len(docs),
        "chunks": len(chunk_records),
        "embed_model": config.embed_model,
        "index_path": str((config.index_dir / "faiss.index").as_posix()),
        "meta_path": str((config.index_dir / "meta.json").as_posix()),
    }
    with (config.index_dir / "build_info.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    config = Config.from_env()
    result = build_index(config)
    print("Index construit avec succes:")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
