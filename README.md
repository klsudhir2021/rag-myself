# 📚 Local RAG Assistant

A fully local Retrieval-Augmented Generation (RAG) system that answers questions
from your own documents using **ChromaDB** (vector store), **HuggingFace** 
(embeddings), and **Claude** (LLM).

---

## 🗂️ Project Structure

```
rag_project/
│
├── documents/          ← 📂 PUT YOUR FILES HERE (.pdf, .txt, .docx, .md)
├── chroma_db/          ← Auto-created vector store (do not edit)
│
├── config.py           ← All settings in one place
├── ingest.py           ← Load & index documents → ChromaDB
├── rag_engine.py       ← Core RAG chain (retriever + LLM)
├── query.py            ← CLI chat interface
├── app.py              ← Streamlit web UI
│
├── requirements.txt
├── .env.example
└── .streamlit/
    └── config.toml     ← UI theme
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
```

### 3. Add your documents

Copy any `.pdf`, `.txt`, `.docx`, or `.md` files into the `documents/` folder.

### 4. Index the documents

```bash
python ingest.py
```

To wipe and re-index from scratch:

```bash
python ingest.py --reset
```

### 5a. Use the Web UI (recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### 5b. Use the CLI

```bash
# Interactive mode
python query.py

# Single question
python query.py -q "What does the document say about X?"
```

---

## ⚙️ Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 500 | Characters per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `TOP_K` | 5 | Chunks retrieved per query |
| `LLM_MODEL` | claude-sonnet-4-20250514 | Claude model |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Local embedding model |

---

## 🔄 Adding New Documents

1. Drop new files into `documents/`
2. Run `python ingest.py` (adds new docs without clearing old ones)
3. Or click **▶ Ingest** in the Streamlit sidebar

To replace everything from scratch:
```bash
python ingest.py --reset
```

---

## 🧠 How It Works

```
Your Question
     │
     ▼
Embed Question  (HuggingFace all-MiniLM-L6-v2)
     │
     ▼
ChromaDB  ──► Top-K most similar chunks
     │
     ▼
Build Prompt  (chunks + question)
     │
     ▼
Claude API  ──► Answer (grounded in your docs)
```
