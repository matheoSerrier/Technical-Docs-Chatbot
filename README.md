# RAG Tech Docs Bot (Local)

Chatbot RAG local en Python qui repond a vos questions en s'appuyant uniquement sur votre documentation technique (`.md`, `.txt`, `.html`, `.htm`).

## Prerequis
- Python 3.11+
- Ollama installe localement
- Un modele Ollama charge (par defaut: `llama3`)

## Installation
```bash
pip install -r requirements.txt
```

## Lancer Ollama
```bash
ollama serve
ollama pull llama3
```

## Utilisation
1. Placez vos docs dans `data/raw/` (recursif, `.md`, `.txt`, `.html`, `.htm`)
2. Construisez l'index:
```bash
python -m src.ingest
```
3. Lancez l'UI:
```bash
streamlit run app/streamlit_app.py
```

## Variables d'environnement
- `OLLAMA_HOST` (defaut: `http://localhost:11434`)
- `OLLAMA_MODEL` (defaut: `llama3`)
- `EMBED_MODEL` (defaut: `all-MiniLM-L6-v2`)
- `CHUNK_SIZE` (defaut: `1500`)
- `CHUNK_OVERLAP` (defaut: `200`)
- `TOP_K` (defaut: `5`)
- `DATA_DIR` (defaut: `data/raw`)
- `INDEX_DIR` (defaut: `index`)

## Depannage
- Erreur de connexion Ollama: verifier `ollama serve` et le port `11434`.
- Modele introuvable: executer `ollama pull <modele>` puis mettre `OLLAMA_MODEL`.
- Resultats obsoletes: reconstruire l'index via `python -m src.ingest` ou bouton `Rebuild index` dans Streamlit.
