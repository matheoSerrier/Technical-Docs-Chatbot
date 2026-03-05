from __future__ import annotations

from typing import Any


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append({"text": piece, "start": start, "end": end})
        if end >= text_len:
            break
        start = end - overlap

    return chunks
