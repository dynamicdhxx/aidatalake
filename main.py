"""
Personal AI Data Lake - Main Application Entry Point

A local/private data warehouse with RAG interface.
No cloud APIs required - runs entirely on your machine.
"""

import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from core.config import settings
from api import ingest_router, query_router, health_router

# UI directory
UI_DIR = Path(__file__).parent / "ui"


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("=" * 60)
    logger.info("🚀 Personal AI Data Lake Starting...")
    logger.info("=" * 60)
    logger.info(f"📁 Vector Store: {settings.vector_store_path}")
    logger.info(f"📁 BM25 Index: {settings.bm25_index_path}")
    logger.info(f"🧠 Embedding Model: {settings.embedding_model}")
    logger.info(f"🤖 LLM Model: {settings.ollama_model} @ {settings.ollama_base_url}")
    logger.info(f"📊 Chunk Size: {settings.chunk_size}, Overlap: {settings.chunk_overlap}")
    logger.info("=" * 60)
    
    # Initialize components (they auto-initialize on first use)
    from core.store import vector_store
    from core.bm25_index import bm25_index
    
    logger.info(f"📦 Vector Store: {vector_store.count} documents")
    logger.info(f"📦 BM25 Index: {bm25_index.count} documents")
    logger.info("✅ System ready!")
    logger.info("=" * 60)
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down Personal AI Data Lake...")


# Create FastAPI application
app = FastAPI(
    title="Personal AI Data Lake",
    description="""
    A local/private data warehouse with RAG (Retrieval Augmented Generation) interface.
    
    ## Features
    
    - **Ingest** PDFs, URLs, text files, and email exports
    - **Hybrid Search** combining BM25 + vector embeddings
    - **Query** using LangChain + Ollama for local LLM inference
    - **100% Local** - no cloud APIs required
    
    ## Quick Start
    
    1. **Ingest a document**: POST to `/ingest/path`, `/ingest/url`, or `/ingest/text`
    2. **Ask a question**: POST to `/query/ask`
    3. **Search documents**: POST to `/query/search`
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure as needed for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(ingest_router)
app.include_router(query_router)
app.include_router(health_router)


@app.get("/api")
async def api_info():
    """API information endpoint."""
    return {
        "name": "Personal AI Data Lake",
        "version": "1.0.0",
        "description": "Local/private data warehouse with RAG interface",
        "docs": "/docs",
        "endpoints": {
            "ingest": "/ingest",
            "query": "/query",
            "health": "/health",
        },
    }


# Serve UI static files
if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
    
    @app.get("/")
    async def serve_ui():
        """Serve the main UI."""
        return FileResponse(UI_DIR / "index.html")
    
    @app.get("/{filename:path}")
    async def serve_static(filename: str):
        """Serve static files."""
        file_path = UI_DIR / filename
        if file_path.exists() and file_path.is_file():
            return FileResponse(file_path)
        # Fallback to index.html for SPA routing
        return FileResponse(UI_DIR / "index.html")
else:
    @app.get("/")
    async def root():
        """Root endpoint (no UI available)."""
        return {
            "name": "Personal AI Data Lake",
            "message": "API is running. UI not found.",
            "docs": "/docs",
        }


def main():
    """Run the application."""
    logger.info(f"Starting server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,  # Set to True for development
        log_level="info",
    )


if __name__ == "__main__":
    main()

