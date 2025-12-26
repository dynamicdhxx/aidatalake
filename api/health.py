"""Health check endpoint."""

from fastapi import APIRouter
from pydantic import BaseModel
from typing import Dict, Any
import logging

from core.config import settings
from core.store import vector_store
from core.bm25_index import bm25_index

router = APIRouter(prefix="/health", tags=["health"])
logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str = "1.0.0"
    components: Dict[str, Any]


class StatsResponse(BaseModel):
    """System statistics response."""
    vector_store: Dict[str, Any]
    bm25_index: Dict[str, Any]
    settings: Dict[str, Any]


@router.get("", response_model=HealthResponse)
@router.get("/", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Check the health of all system components.
    """
    components = {}
    overall_status = "healthy"
    
    # Check vector store
    try:
        vector_count = vector_store.count
        components["vector_store"] = {
            "status": "healthy",
            "document_count": vector_count,
        }
    except Exception as e:
        components["vector_store"] = {
            "status": "unhealthy",
            "error": str(e),
        }
        overall_status = "degraded"
    
    # Check BM25 index
    try:
        bm25_count = bm25_index.count
        components["bm25_index"] = {
            "status": "healthy",
            "document_count": bm25_count,
        }
    except Exception as e:
        components["bm25_index"] = {
            "status": "unhealthy",
            "error": str(e),
        }
        overall_status = "degraded"
    
    # Check Ollama connection (optional)
    try:
        import requests
        response = requests.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=5
        )
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            components["ollama"] = {
                "status": "healthy",
                "available_models": model_names,
            }
        else:
            components["ollama"] = {
                "status": "unavailable",
                "message": "Ollama server not responding",
            }
    except Exception as e:
        components["ollama"] = {
            "status": "unavailable",
            "message": "Ollama not running (optional for ingestion)",
        }
    
    return HealthResponse(
        status=overall_status,
        components=components,
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    """
    Get detailed statistics about the system.
    """
    return StatsResponse(
        vector_store=vector_store.get_stats(),
        bm25_index=bm25_index.get_stats(),
        settings={
            "embedding_model": settings.embedding_model,
            "ollama_model": settings.ollama_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k_vectors": settings.top_k_vectors,
            "top_k_bm25": settings.top_k_bm25,
            "hybrid_alpha": settings.hybrid_alpha,
        },
    )


@router.get("/ready")
async def readiness_check():
    """
    Simple readiness probe for container orchestration.
    """
    return {"ready": True}


@router.get("/live")
async def liveness_check():
    """
    Simple liveness probe for container orchestration.
    """
    return {"alive": True}

