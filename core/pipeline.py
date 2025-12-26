"""Document ingestion pipeline: load → split → embed → store."""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import dataclass
import logging
import json
import hashlib

from langchain.text_splitter import RecursiveCharacterTextSplitter

from .config import settings
from .loaders import PDFLoader, URLLoader, TextLoader, EmailLoader, Document
from .embedder import embedder
from .store import vector_store
from .bm25_index import bm25_index

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Result of document ingestion."""
    success: bool
    source: str
    doc_type: str
    chunks_created: int
    doc_ids: List[str]
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "source": self.source,
            "doc_type": self.doc_type,
            "chunks_created": self.chunks_created,
            "doc_ids": self.doc_ids,
            "error": self.error,
        }


class IngestionPipeline:
    """
    Orchestrates the complete document ingestion process:
    1. Load document from source (PDF, URL, text, email)
    2. Split into chunks
    3. Generate embeddings
    4. Store in vector database and BM25 index
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        """
        Initialize the ingestion pipeline.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        # Initialize loaders
        self.loaders = [
            PDFLoader(),
            URLLoader(),
            TextLoader(),
            EmailLoader(),
        ]
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        
        logger.info(f"Ingestion pipeline initialized (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
    
    def ingest(self, source: str) -> IngestionResult:
        """
        Ingest a document from any supported source.
        
        Args:
            source: File path or URL to ingest
            
        Returns:
            IngestionResult with details of the operation
        """
        logger.info(f"Starting ingestion: {source}")
        
        try:
            # Step 1: Find appropriate loader
            loader = self._get_loader(source)
            if loader is None:
                return IngestionResult(
                    success=False,
                    source=source,
                    doc_type="unknown",
                    chunks_created=0,
                    doc_ids=[],
                    error=f"No loader available for source: {source}",
                )
            
            # Step 2: Load document
            documents = loader.load(source)
            if not documents:
                return IngestionResult(
                    success=False,
                    source=source,
                    doc_type=loader.__class__.__name__,
                    chunks_created=0,
                    doc_ids=[],
                    error="No content extracted from source",
                )
            
            # Step 3: Split into chunks
            chunks = self._split_documents(documents)
            if not chunks:
                return IngestionResult(
                    success=False,
                    source=source,
                    doc_type=documents[0].doc_type if documents else "unknown",
                    chunks_created=0,
                    doc_ids=[],
                    error="No chunks created from document",
                )
            
            # Step 4: Generate embeddings
            contents = [chunk["content"] for chunk in chunks]
            embeddings = embedder.embed_texts(contents)
            
            # Step 5: Prepare data for storage
            doc_ids = [chunk["doc_id"] for chunk in chunks]
            metadatas = [chunk["metadata"] for chunk in chunks]
            metadata_jsons = [json.dumps(m) for m in metadatas]
            
            # Step 6: Store in vector database
            vector_store.add_documents(
                doc_ids=doc_ids,
                contents=contents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            
            # Step 7: Store in BM25 index
            bm25_index.add_documents(
                doc_ids=doc_ids,
                contents=contents,
                metadatas=metadata_jsons,
            )
            
            doc_type = documents[0].doc_type if documents else "unknown"
            
            logger.info(f"Ingestion complete: {len(chunks)} chunks from {source}")
            
            return IngestionResult(
                success=True,
                source=source,
                doc_type=doc_type,
                chunks_created=len(chunks),
                doc_ids=doc_ids,
            )
            
        except Exception as e:
            logger.error(f"Ingestion failed for {source}: {e}")
            return IngestionResult(
                success=False,
                source=source,
                doc_type="unknown",
                chunks_created=0,
                doc_ids=[],
                error=str(e),
            )
    
    def ingest_text(
        self,
        text: str,
        metadata: Dict[str, Any] = None,
        source_name: str = "direct_text",
    ) -> IngestionResult:
        """
        Ingest raw text directly without file loading.
        
        Args:
            text: Raw text content to ingest
            metadata: Optional metadata to attach
            source_name: Name for the source
            
        Returns:
            IngestionResult with details of the operation
        """
        logger.info(f"Ingesting raw text: {source_name}")
        
        try:
            if not text or not text.strip():
                return IngestionResult(
                    success=False,
                    source=source_name,
                    doc_type="text",
                    chunks_created=0,
                    doc_ids=[],
                    error="Empty text provided",
                )
            
            # Create document
            base_metadata = {
                "source": source_name,
                "doc_type": "text",
                "loader": "DirectText",
            }
            if metadata:
                base_metadata.update(metadata)
            
            doc = Document(content=text.strip(), metadata=base_metadata)
            
            # Split into chunks
            chunks = self._split_documents([doc])
            
            if not chunks:
                return IngestionResult(
                    success=False,
                    source=source_name,
                    doc_type="text",
                    chunks_created=0,
                    doc_ids=[],
                    error="No chunks created from text",
                )
            
            # Generate embeddings
            contents = [chunk["content"] for chunk in chunks]
            embeddings = embedder.embed_texts(contents)
            
            # Prepare data
            doc_ids = [chunk["doc_id"] for chunk in chunks]
            metadatas = [chunk["metadata"] for chunk in chunks]
            metadata_jsons = [json.dumps(m) for m in metadatas]
            
            # Store in both indexes
            vector_store.add_documents(
                doc_ids=doc_ids,
                contents=contents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            
            bm25_index.add_documents(
                doc_ids=doc_ids,
                contents=contents,
                metadatas=metadata_jsons,
            )
            
            logger.info(f"Text ingestion complete: {len(chunks)} chunks")
            
            return IngestionResult(
                success=True,
                source=source_name,
                doc_type="text",
                chunks_created=len(chunks),
                doc_ids=doc_ids,
            )
            
        except Exception as e:
            logger.error(f"Text ingestion failed: {e}")
            return IngestionResult(
                success=False,
                source=source_name,
                doc_type="text",
                chunks_created=0,
                doc_ids=[],
                error=str(e),
            )
    
    def ingest_batch(self, sources: List[str]) -> List[IngestionResult]:
        """
        Ingest multiple documents.
        
        Args:
            sources: List of file paths or URLs
            
        Returns:
            List of IngestionResult objects
        """
        results = []
        for source in sources:
            result = self.ingest(source)
            results.append(result)
        return results
    
    def _get_loader(self, source: str):
        """Find the appropriate loader for a source."""
        for loader in self.loaders:
            if loader.can_load(source):
                return loader
        return None
    
    def _split_documents(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Split documents into chunks with metadata."""
        chunks = []
        
        for doc in documents:
            # Split text
            texts = self.text_splitter.split_text(doc.content)
            
            for i, text in enumerate(texts):
                # Create unique chunk ID
                chunk_hash = hashlib.sha256(
                    f"{doc.doc_id}_{i}_{text[:100]}".encode()
                ).hexdigest()[:12]
                chunk_id = f"chunk_{chunk_hash}"
                
                # Create chunk metadata
                chunk_metadata = doc.metadata.copy()
                chunk_metadata.update({
                    "parent_doc_id": doc.doc_id,
                    "chunk_index": i,
                    "total_chunks": len(texts),
                    "chunk_size": len(text),
                })
                
                chunks.append({
                    "doc_id": chunk_id,
                    "content": text,
                    "metadata": chunk_metadata,
                })
        
        return chunks
    
    def get_supported_types(self) -> List[str]:
        """Get list of supported file types."""
        types = []
        for loader in self.loaders:
            if hasattr(loader, "SUPPORTED_EXTENSIONS"):
                types.extend(loader.SUPPORTED_EXTENSIONS)
        types.append("http/https URLs")
        return list(set(types))


# Global pipeline instance
ingestion_pipeline = IngestionPipeline()

