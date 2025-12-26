"""Vector store implementation using ChromaDB."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
import json

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import settings
from .embedder import embedder

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a single search result."""
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
        }


class VectorStore:
    """
    ChromaDB-based vector store for document embeddings.
    Persists to local disk for privacy.
    """
    
    def __init__(self, collection_name: str = None, persist_directory: str = None):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name for the Chroma collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name or settings.collection_name
        self.persist_directory = persist_directory or str(settings.vector_store_path)
        
        # Initialize Chroma client with persistence
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,  # Privacy first
                allow_reset=True,
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        
        logger.info(f"Vector store initialized: {self.collection_name} ({self.count} documents)")
    
    @property
    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()
    
    def add_documents(
        self,
        doc_ids: List[str],
        contents: List[str],
        metadatas: List[Dict[str, Any]] = None,
        embeddings: List[List[float]] = None,
    ) -> int:
        """
        Add documents to the vector store.
        
        Args:
            doc_ids: Unique identifiers for each document
            contents: Text content of each document
            metadatas: Optional metadata for each document
            embeddings: Optional pre-computed embeddings
            
        Returns:
            Number of documents added
        """
        if not doc_ids or not contents:
            return 0
        
        if len(doc_ids) != len(contents):
            raise ValueError("doc_ids and contents must have the same length")
        
        # Generate embeddings if not provided
        if embeddings is None:
            logger.info(f"Generating embeddings for {len(contents)} documents")
            embeddings = embedder.embed_texts(contents)
        
        # Ensure metadatas exists and is serializable
        if metadatas is None:
            metadatas = [{} for _ in doc_ids]
        
        # Chroma requires metadata values to be str, int, float, or bool
        clean_metadatas = []
        for meta in metadatas:
            clean_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                elif v is None:
                    clean_meta[k] = ""
                else:
                    clean_meta[k] = json.dumps(v)
            clean_metadatas.append(clean_meta)
        
        # Add to collection
        self.collection.add(
            ids=doc_ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=clean_metadatas,
        )
        
        logger.info(f"Added {len(doc_ids)} documents to vector store")
        return len(doc_ids)
    
    def search(
        self,
        query: str,
        top_k: int = None,
        where: Dict[str, Any] = None,
        where_document: Dict[str, Any] = None,
    ) -> List[SearchResult]:
        """
        Search for similar documents using vector similarity.
        
        Args:
            query: Query text to search for
            top_k: Number of results to return
            where: Optional metadata filter
            where_document: Optional document content filter
            
        Returns:
            List of SearchResult objects
        """
        top_k = top_k or settings.top_k_vectors
        
        # Generate query embedding
        query_embedding = embedder.embed_text(query)
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"],
        )
        
        # Convert to SearchResult objects
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                # Chroma returns distances, convert to similarity score
                # For cosine distance: similarity = 1 - distance
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance
                
                search_results.append(SearchResult(
                    doc_id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                    score=score,
                ))
        
        return search_results
    
    def search_by_embedding(
        self,
        embedding: List[float],
        top_k: int = None,
    ) -> List[SearchResult]:
        """
        Search using a pre-computed embedding vector.
        
        Args:
            embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of SearchResult objects
        """
        top_k = top_k or settings.top_k_vectors
        
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance
                
                search_results.append(SearchResult(
                    doc_id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                    score=score,
                ))
        
        return search_results
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific document by ID.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document dict or None if not found
        """
        results = self.collection.get(
            ids=[doc_id],
            include=["documents", "metadatas"],
        )
        
        if results["ids"]:
            return {
                "doc_id": results["ids"][0],
                "content": results["documents"][0] if results["documents"] else "",
                "metadata": results["metadatas"][0] if results["metadatas"] else {},
            }
        return None
    
    def delete_documents(self, doc_ids: List[str]) -> int:
        """
        Delete documents by ID.
        
        Args:
            doc_ids: List of document IDs to delete
            
        Returns:
            Number of documents deleted
        """
        if not doc_ids:
            return 0
        
        self.collection.delete(ids=doc_ids)
        logger.info(f"Deleted {len(doc_ids)} documents from vector store")
        return len(doc_ids)
    
    def clear(self):
        """Delete all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.count,
            "persist_directory": self.persist_directory,
        }


# Global vector store instance
vector_store = VectorStore()

