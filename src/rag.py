from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import Config
from .ollama_client import OllamaClient
from .store import load_index

FALLBACK_ANSWER = "Je ne trouve pas l'information dans la documentation fournie."


@dataclass(slots=True)
class RetrievedChunk:
    source_path: str
    chunk_id: int
    text: str
    start_char: int
    end_char: int
    title: str | None
    score: float


class RAGEngine:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config.from_env()
        self.index, self.metadata = load_index(self.config.index_dir)
        self.embedder = SentenceTransformer(self.config.embed_model)
        self.ollama = OllamaClient(
            host=self.config.ollama_host,
            model=self.config.ollama_model,
        )

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.config.top_k
        query = self.embedder.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query = np.asarray(query, dtype=np.float32)

        scores, indices = self.index.search(query, k)
        found: list[RetrievedChunk] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = self.metadata[idx]
            found.append(
                RetrievedChunk(
                    source_path=item["source_path"],
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    start_char=item["start_char"],
                    end_char=item["end_char"],
                    title=item.get("title"),
                    score=float(score),
                )
            )

        return found

    def build_prompt(self, question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
        system_prompt = (
            "Tu es un assistant RAG strict. Reponds uniquement avec le contexte fourni. "
            "N'invente rien. Si l'information n'est pas presente dans le contexte, "
            "reponds exactement: Je ne trouve pas l'information dans la documentation fournie."
        )

        context_blocks: list[str] = []
        for chunk in chunks:
            ref = f"[{chunk.source_path}#{chunk.chunk_id}]"
            context_blocks.append(f"{ref}\n{chunk.text}")

        context_joined = "\n\n".join(context_blocks)
        user_prompt = (
            f"Question:\n{question}\n\n"
            "Contexte:\n"
            f"{context_joined}\n\n"
            "Consignes:\n"
            "- Cite seulement des informations presentes dans le contexte.\n"
            "- Si information absente: reponds exactement la phrase imposee.\n"
            "- Termine par une section `Sources` listant les references utilisees."
        )

        return system_prompt, user_prompt

    def answer(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        question = question.strip()
        if not question:
            return {"answer": FALLBACK_ANSWER, "sources": []}

        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return {"answer": FALLBACK_ANSWER, "sources": []}

        system_prompt, user_prompt = self.build_prompt(question, chunks)
        answer_text = self.ollama.chat(system_prompt, user_prompt)

        sources = [
            {
                "source_path": c.source_path,
                "chunk_id": c.chunk_id,
                "score": c.score,
                "excerpt": c.text[:220].replace("\n", " "),
            }
            for c in chunks
        ]

        return {
            "answer": answer_text,
            "sources": sources,
            "retrieved": [asdict(c) for c in chunks],
        }


def answer(question: str, top_k: int | None = None) -> dict[str, Any]:
    engine = RAGEngine()
    return engine.answer(question, top_k=top_k)
