from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config
from src.ingest import build_index
from src.rag import FALLBACK_ANSWER, RAGEngine
from src.store import index_exists

st.set_page_config(page_title="RAG Tech Docs Bot", page_icon="📚", layout="wide")
st.title("RAG Tech Docs Bot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "engine" not in st.session_state:
    st.session_state.engine = None

with st.sidebar:
    st.header("Configuration")
    ollama_host = st.text_input("OLLAMA_HOST", value="http://localhost:11434")
    ollama_model = st.text_input("OLLAMA_MODEL", value="llama3")
    embed_model = st.text_input("EMBED_MODEL", value="all-MiniLM-L6-v2")
    top_k = st.number_input("TOP_K", min_value=1, max_value=20, value=5, step=1)
    chunk_size = st.number_input("CHUNK_SIZE", min_value=200, max_value=5000, value=1500, step=50)
    chunk_overlap = st.number_input("CHUNK_OVERLAP", min_value=0, max_value=1000, value=200, step=20)

    config = Config(
        ollama_host=ollama_host,
        ollama_model=ollama_model,
        embed_model=embed_model,
        top_k=int(top_k),
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
    )

    rebuild = st.button("Rebuild index", use_container_width=True)

    if rebuild:
        with st.spinner("Indexation en cours..."):
            try:
                summary = build_index(config)
                st.session_state.engine = None
                st.success(f"Index reconstruit ({summary['chunks']} chunks).")
            except Exception as exc:
                st.error(str(exc))

has_index = index_exists(config.index_dir)

if not has_index:
    st.warning("Index absent. Ajoutez des docs dans `data/raw`, puis cliquez sur `Rebuild index`.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.markdown("**Sources**")
            for src in message["sources"]:
                st.caption(
                    f"- {src['source_path']}#{src['chunk_id']} (score={src['score']:.3f})\n"
                    f"  {src['excerpt']}"
                )

question = st.chat_input("Posez une question sur votre documentation...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not has_index:
        reply = {"answer": FALLBACK_ANSWER, "sources": []}
    else:
        if st.session_state.engine is None:
            try:
                st.session_state.engine = RAGEngine(config)
            except Exception as exc:
                st.error(str(exc))
                st.stop()

        with st.chat_message("assistant"):
            with st.spinner("Generation en cours..."):
                try:
                    reply = st.session_state.engine.answer(question, top_k=int(top_k))
                except Exception as exc:
                    reply = {"answer": f"Erreur: {exc}", "sources": []}

            st.markdown(reply["answer"])
            if reply.get("sources"):
                st.markdown("**Sources**")
                for src in reply["sources"]:
                    st.caption(
                        f"- {src['source_path']}#{src['chunk_id']} (score={src['score']:.3f})\n"
                        f"  {src['excerpt']}"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply["answer"],
            "sources": reply.get("sources", []),
        }
    )
