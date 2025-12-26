# 🗄️ Personal AI Data Lake

A **local/private** data warehouse with RAG (Retrieval Augmented Generation) interface. No cloud APIs required - runs entirely on your machine.

```
              ┌───────────────────────┐
              │ User / Frontend (UI)  │
              └───────────┬───────────┘
                          │ REST API
                          ▼
                 ┌─────────────────────┐
                 │  FastAPI Backend    │
                 ├─────────────────────┤
                 │ /ingest             │
                 │ /query              │
                 │ /health             │
                 └─────────┬───────────┘
                           │
                           ▼
         ┌─────────────────────────────────────┐
         │        Ingestion Pipeline           │
         │  (Loader → Splitter → Embeddings)   │
         └──────────────────┬──────────────────┘
                            │
                            ▼
               ┌──────────────────────────┐
               │ Vector Store (Chroma)    │
               │ + BM25 Index (Whoosh)    │
               └───────────┬──────────────┘
                           │
                           ▼
             ┌─────────────────────────────────┐
             │ LangChain Retrieval + QA Chain  │
             │ LLM: Ollama (llama2/mistral)    │
             └─────────────────────────────────┘
```

## ✨ Features

- **📥 Multi-format Ingestion**: PDFs, URLs, text files, markdown, email exports (.eml, .mbox)
- **🔍 Hybrid Search**: Combines BM25 lexical search with dense vector embeddings
- **🧠 Local LLM**: Uses Ollama for 100% local inference (llama2, mistral, llama3, etc.)
- **🔒 Privacy First**: All data stays on your machine - no cloud APIs
- **⚡ Fast Retrieval**: Reciprocal Rank Fusion for superior search quality
- **📊 Persistent Storage**: ChromaDB + Whoosh for durable indexes

## 🚀 Quick Start

### Prerequisites

1. **Python 3.10+**
2. **Ollama** (for local LLM inference)
   ```bash
   # Install Ollama (macOS)
   brew install ollama
   
   # Or download from https://ollama.ai
   
   # Pull a model
   ollama pull llama2
   # or
   ollama pull mistral
   ```

### Installation

```bash
# Clone/navigate to the project
cd aidatalake

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Server

```bash
# Start Ollama (in a separate terminal)
ollama serve

# Start the API server
python main.py
```

The API will be available at `http://localhost:8000`

- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## 📖 API Usage

### Ingest Documents

```bash
# Ingest a PDF file
curl -X POST "http://localhost:8000/ingest/path" \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/document.pdf"}'

# Ingest a URL
curl -X POST "http://localhost:8000/ingest/url" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/article"}'

# Ingest raw text
curl -X POST "http://localhost:8000/ingest/text" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your content here...", "source_name": "my_notes"}'

# Upload a file
curl -X POST "http://localhost:8000/ingest/upload" \
  -F "file=@/path/to/document.pdf"
```

### Query Your Data

```bash
# Ask a question (with LLM answer)
curl -X POST "http://localhost:8000/query/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the key points about machine learning?",
    "top_k": 5,
    "retrieval_mode": "hybrid",
    "use_llm": true
  }'

# Search documents (without LLM)
curl -X POST "http://localhost:8000/query/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning",
    "top_k": 10,
    "retrieval_mode": "hybrid"
  }'
```

### Retrieval Modes

| Mode | Description |
|------|-------------|
| `hybrid` | Combines BM25 + vector search (recommended) |
| `vector` | Dense embedding similarity only |
| `bm25` | Keyword/lexical search only |

## ⚙️ Configuration

Create a `.env` file to customize settings:

```env
# Embedding model (HuggingFace)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Ollama settings
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama2
OLLAMA_TEMPERATURE=0.1

# Chunking settings
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Retrieval settings
TOP_K_VECTORS=5
TOP_K_BM25=5
HYBRID_ALPHA=0.5  # 0=pure BM25, 1=pure vector

# API settings
API_HOST=0.0.0.0
API_PORT=8000
```

## 📁 Project Structure

```
aidatalake/
│
├── api/                         # FastAPI endpoints
│   ├── ingest.py               # Document ingestion
│   ├── query.py                # Search & QA
│   └── health.py               # Health checks
│
├── core/
│   ├── loaders/                # Document loaders
│   │   ├── pdf_loader.py      # PDF files
│   │   ├── url_loader.py      # Web pages
│   │   ├── text_loader.py     # TXT/MD files
│   │   └── email_loader.py    # EML/MBOX files
│   │
│   ├── config.py               # Configuration
│   ├── embedder.py             # HuggingFace embeddings
│   ├── store.py                # ChromaDB vector store
│   ├── bm25_index.py           # Whoosh BM25 index
│   ├── retriever.py            # Hybrid retrieval
│   └── pipeline.py             # Ingestion pipeline
│
├── vector_store/               # Chroma persistent DB
├── indexes/                    # BM25 indexes
├── main.py                     # Application entry point
├── requirements.txt            # Dependencies
└── README.md
```

## 🔧 Development

```bash
# Run with auto-reload for development
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Run tests (if added)
pytest tests/
```

## 📝 Supported File Types

| Type | Extensions |
|------|------------|
| PDF | `.pdf` |
| Text | `.txt`, `.text` |
| Markdown | `.md`, `.markdown`, `.rst` |
| Email | `.eml`, `.mbox` |
| URL | `http://`, `https://` |

## 🤝 Contributing

Feel free to submit issues and pull requests!

## 📄 License

MIT License - Use freely for personal and commercial projects.

---

Built with ❤️ using FastAPI, LangChain, ChromaDB, Whoosh, and Ollama.

