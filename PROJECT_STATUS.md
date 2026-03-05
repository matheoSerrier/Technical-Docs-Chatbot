# PROJECT_STATUS

## Etat global
- Date: 2026-03-05
- Objectif: MVP RAG local (ingestion + retrieval + generation Ollama + UI Streamlit)

## Checklist
- [x] Initialisation structure projet
- [x] Chargement config via variables d'environnement
- [x] Ingestion `.md` / `.txt` / `.html` / `.htm` depuis `data/raw` (recursif)
- [x] Chunking configurable (`chunk_size`, `chunk_overlap`)
- [x] Embeddings via `sentence-transformers`
- [x] Indexation locale FAISS + metadata JSON
- [x] Retrieval `top_k` depuis l'index
- [x] Generation via API locale Ollama
- [x] UI chat Streamlit avec historique
- [x] Affichage des sources (fichier + chunk + extrait)
- [x] README d'installation et execution
- [x] Correction import `src` dans Streamlit
- [x] Correction serialization des chunks recuperes (`RetrievedChunk`)
- [x] Ajout `.gitignore` (venv/caches/index/data locale)
- [x] Creation documentation technique HTML du projet
- [ ] Tests automatises (unitaire/integration)
- [ ] Support PDF (V2)

## Structure actuelle du repo
```text
.
├── app/
│   └── streamlit_app.py
├── data/
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
├── index/
│   ├── .gitkeep
│   ├── build_info.json
│   ├── faiss.index
│   └── meta.json
├── src/
│   ├── __init__.py
│   ├── chunking.py
│   ├── config.py
│   ├── ingest.py
│   ├── ollama_client.py
│   ├── rag.py
│   └── store.py
├── .gitignore
├── documentation-technique.html
├── PROJECT_STATUS.md
├── README.md
├── requirements.txt
└── prompt.txt.txt
```

## Commandes de test rapide
```bash
# 1) Installer dependances
pip install -r requirements.txt

# 2) Lancer Ollama (terminal separe)
ollama serve
ollama pull llama3

# 3) Construire index
python -m src.ingest

# 4) Lancer chatbot
streamlit run app/streamlit_app.py
```

## Parametres importants
- `OLLAMA_HOST`: `http://localhost:11434`
- `OLLAMA_MODEL`: `llama3`
- `EMBED_MODEL`: `all-MiniLM-L6-v2`
- `CHUNK_SIZE`: `1500`
- `CHUNK_OVERLAP`: `200`
- `TOP_K`: `5`
- `DATA_DIR`: `data/raw`
- `INDEX_DIR`: `index`

## Prochains pas recommandes
1. Ajouter des tests unitaires pour `chunk_text`, `build_index`, `retrieve`.
2. Ajouter un seuil de pertinence (score minimum) pour renforcer l'anti-hallucination.
3. Ajouter un mode debug UI pour afficher le contexte complet envoye au LLM.
4. Preparer extension PDF dans un module dedie d'extraction de texte.

## Changelog court
- 2026-03-05: Creation MVP complet from scratch.
- 2026-03-05: Ajout ingestion `.md/.txt` + embeddings + FAISS + meta.
- 2026-03-05: Ajout moteur RAG + client Ollama + policy anti-hallucination.
- 2026-03-05: Ajout interface Streamlit avec historique et sources.
- 2026-03-05: Ajout `README.md` et `requirements.txt`.
- 2026-03-05: Ajout support natif `.html/.htm` dans l'ingestion (extraction texte).
- 2026-03-05: Correction import Streamlit (`src` resolu via ajout du root projet au `sys.path`).
- 2026-03-05: Correction `RetrievedChunk` (remplacement de `__dict__` par `dataclasses.asdict`).
- 2026-03-05: Ajout d'un `.gitignore` (Python/venv/caches/index genere/data locale).
- 2026-03-05: Creation de `documentation-technique.html` (doc technique complete du projet).
