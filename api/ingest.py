"""Document ingestion API endpoints."""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
import tempfile
from pathlib import Path

from core.pipeline import ingestion_pipeline, IngestionResult
from core.store import vector_store
from core.bm25_index import bm25_index

router = APIRouter(prefix="/ingest", tags=["ingest"])
logger = logging.getLogger(__name__)


# Request/Response Models

class IngestPathRequest(BaseModel):
    """Request to ingest from a file path."""
    path: str = Field(..., description="Path to file to ingest")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class IngestURLRequest(BaseModel):
    """Request to ingest from a URL."""
    url: str = Field(..., description="URL to fetch and ingest")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class IngestTextRequest(BaseModel):
    """Request to ingest raw text."""
    text: str = Field(..., description="Text content to ingest")
    source_name: str = Field("direct_text", description="Name for this text source")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class IngestBatchRequest(BaseModel):
    """Request to ingest multiple sources."""
    sources: List[str] = Field(..., description="List of file paths or URLs")


class IngestResponse(BaseModel):
    """Response from ingestion operation."""
    success: bool
    source: str
    doc_type: str
    chunks_created: int
    doc_ids: List[str]
    error: Optional[str] = None


class BatchIngestResponse(BaseModel):
    """Response from batch ingestion."""
    total: int
    successful: int
    failed: int
    results: List[IngestResponse]


class DeleteRequest(BaseModel):
    """Request to delete documents."""
    doc_ids: List[str] = Field(..., description="Document IDs to delete")


class DeleteResponse(BaseModel):
    """Response from delete operation."""
    deleted_count: int
    doc_ids: List[str]


# Endpoints

@router.post("/path", response_model=IngestResponse)
async def ingest_path(request: IngestPathRequest) -> IngestResponse:
    """
    Ingest a document from a local file path.
    
    Supports: PDF, TXT, MD, EML, MBOX files
    """
    logger.info(f"Ingest request for path: {request.path}")
    
    # Validate path exists
    path = Path(request.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {request.path}")
    
    result = ingestion_pipeline.ingest(str(path.absolute()))
    
    if not result.success:
        raise HTTPException(status_code=400, detail=result.error)
    
    return IngestResponse(**result.to_dict())


@router.post("/url", response_model=IngestResponse)
async def ingest_url(request: IngestURLRequest) -> IngestResponse:
    """
    Ingest content from a URL.
    
    Fetches the webpage and extracts text content.
    """
    logger.info(f"Ingest request for URL: {request.url}")
    
    # Basic URL validation
    if not request.url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    
    result = ingestion_pipeline.ingest(request.url)
    
    if not result.success:
        raise HTTPException(status_code=400, detail=result.error)
    
    return IngestResponse(**result.to_dict())


@router.post("/text", response_model=IngestResponse)
async def ingest_text(request: IngestTextRequest) -> IngestResponse:
    """
    Ingest raw text directly.
    
    Use this for pasting content, notes, or any plain text.
    """
    logger.info(f"Ingest request for text: {request.source_name}")
    
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text content cannot be empty")
    
    result = ingestion_pipeline.ingest_text(
        text=request.text,
        metadata=request.metadata,
        source_name=request.source_name,
    )
    
    if not result.success:
        raise HTTPException(status_code=400, detail=result.error)
    
    return IngestResponse(**result.to_dict())


@router.post("/upload", response_model=IngestResponse)
async def ingest_upload(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),  # JSON string
) -> IngestResponse:
    """
    Ingest an uploaded file.
    
    Supports: PDF, TXT, MD, EML, MBOX files
    """
    logger.info(f"Ingest upload: {file.filename}")
    
    # Get file extension
    filename = file.filename or "uploaded_file"
    suffix = Path(filename).suffix.lower()
    
    supported = {".pdf", ".txt", ".md", ".markdown", ".eml", ".mbox"}
    if suffix not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Supported: {supported}"
        )
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        result = ingestion_pipeline.ingest(tmp_path)
        
        # Update source to original filename
        if result.success:
            result.source = filename
        
        if not result.success:
            raise HTTPException(status_code=400, detail=result.error)
        
        return IngestResponse(**result.to_dict())
        
    finally:
        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/batch", response_model=BatchIngestResponse)
async def ingest_batch(request: IngestBatchRequest) -> BatchIngestResponse:
    """
    Ingest multiple documents at once.
    
    Accepts a mix of file paths and URLs.
    """
    logger.info(f"Batch ingest request for {len(request.sources)} sources")
    
    if not request.sources:
        raise HTTPException(status_code=400, detail="No sources provided")
    
    results = ingestion_pipeline.ingest_batch(request.sources)
    
    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful
    
    return BatchIngestResponse(
        total=len(results),
        successful=successful,
        failed=failed,
        results=[IngestResponse(**r.to_dict()) for r in results],
    )


@router.delete("/documents", response_model=DeleteResponse)
async def delete_documents(request: DeleteRequest) -> DeleteResponse:
    """
    Delete documents by their IDs.
    
    Removes from both vector store and BM25 index.
    """
    logger.info(f"Delete request for {len(request.doc_ids)} documents")
    
    if not request.doc_ids:
        raise HTTPException(status_code=400, detail="No document IDs provided")
    
    # Delete from vector store
    vector_deleted = vector_store.delete_documents(request.doc_ids)
    
    # Delete from BM25 index
    bm25_deleted = bm25_index.delete_documents(request.doc_ids)
    
    return DeleteResponse(
        deleted_count=max(vector_deleted, bm25_deleted),
        doc_ids=request.doc_ids,
    )


@router.get("/types")
async def get_supported_types():
    """
    Get list of supported file types for ingestion.
    """
    return {
        "supported_types": ingestion_pipeline.get_supported_types(),
        "methods": {
            "path": "Local file path",
            "url": "Web URL",
            "text": "Raw text",
            "upload": "File upload",
        },
    }

