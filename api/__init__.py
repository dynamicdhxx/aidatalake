"""FastAPI API endpoints for Personal AI Data Lake."""

from .ingest import router as ingest_router
from .query import router as query_router
from .health import router as health_router

__all__ = ["ingest_router", "query_router", "health_router"]

