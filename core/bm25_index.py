"""BM25 keyword search index using Whoosh."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import logging
import os

from whoosh import index
from whoosh.fields import Schema, TEXT, ID, STORED
from whoosh.qparser import QueryParser, MultifieldParser
from whoosh.analysis import StemmingAnalyzer
from whoosh.scoring import BM25F

from .config import settings

logger = logging.getLogger(__name__)


@dataclass
class BM25Result:
    """Represents a BM25 search result."""
    doc_id: str
    content: str
    metadata_json: str
    score: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata_json": self.metadata_json,
            "score": self.score,
        }


class BM25Index:
    """
    BM25 keyword search index using Whoosh.
    Provides lexical/keyword-based search to complement vector similarity.
    """
    
    INDEX_NAME = "bm25_index"
    
    def __init__(self, index_dir: str = None):
        """
        Initialize the BM25 index.
        
        Args:
            index_dir: Directory to store the index
        """
        self.index_dir = Path(index_dir or settings.bm25_index_path)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        # Define schema
        self.schema = Schema(
            doc_id=ID(stored=True, unique=True),
            content=TEXT(analyzer=StemmingAnalyzer(), stored=True),
            metadata_json=STORED,  # Store metadata as JSON string
        )
        
        # Open or create index
        self._open_or_create_index()
        
        logger.info(f"BM25 index initialized at {self.index_dir}")
    
    def _open_or_create_index(self):
        """Open existing index or create new one."""
        index_path = self.index_dir / self.INDEX_NAME
        
        if index.exists_in(str(index_path)):
            self.ix = index.open_dir(str(index_path))
            logger.info(f"Opened existing BM25 index ({self.count} documents)")
        else:
            index_path.mkdir(parents=True, exist_ok=True)
            self.ix = index.create_in(str(index_path), self.schema)
            logger.info("Created new BM25 index")
    
    @property
    def count(self) -> int:
        """Get the number of documents in the index."""
        with self.ix.searcher() as searcher:
            return searcher.doc_count()
    
    def add_documents(
        self,
        doc_ids: List[str],
        contents: List[str],
        metadatas: List[str] = None,  # JSON strings
    ) -> int:
        """
        Add documents to the BM25 index.
        
        Args:
            doc_ids: Unique identifiers for each document
            contents: Text content of each document
            metadatas: Optional JSON-serialized metadata for each document
            
        Returns:
            Number of documents added
        """
        if not doc_ids or not contents:
            return 0
        
        if len(doc_ids) != len(contents):
            raise ValueError("doc_ids and contents must have the same length")
        
        if metadatas is None:
            metadatas = ["{}"] * len(doc_ids)
        
        writer = self.ix.writer()
        
        try:
            for doc_id, content, metadata in zip(doc_ids, contents, metadatas):
                # Update if exists, otherwise add
                writer.update_document(
                    doc_id=doc_id,
                    content=content,
                    metadata_json=metadata,
                )
            
            writer.commit()
            logger.info(f"Added {len(doc_ids)} documents to BM25 index")
            return len(doc_ids)
            
        except Exception as e:
            writer.cancel()
            logger.error(f"Error adding documents to BM25 index: {e}")
            raise
    
    def search(
        self,
        query: str,
        top_k: int = None,
    ) -> List[BM25Result]:
        """
        Search for documents using BM25.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of BM25Result objects
        """
        top_k = top_k or settings.top_k_bm25
        
        if not query or not query.strip():
            return []
        
        results = []
        
        with self.ix.searcher(weighting=BM25F()) as searcher:
            # Parse query
            parser = QueryParser("content", self.schema)
            parsed_query = parser.parse(query)
            
            # Search
            search_results = searcher.search(parsed_query, limit=top_k)
            
            for hit in search_results:
                results.append(BM25Result(
                    doc_id=hit["doc_id"],
                    content=hit["content"],
                    metadata_json=hit.get("metadata_json", "{}"),
                    score=hit.score,
                ))
        
        return results
    
    def search_multi_field(
        self,
        query: str,
        fields: List[str] = None,
        top_k: int = None,
    ) -> List[BM25Result]:
        """
        Search across multiple fields.
        
        Args:
            query: Query text
            fields: Fields to search in
            top_k: Number of results to return
            
        Returns:
            List of BM25Result objects
        """
        top_k = top_k or settings.top_k_bm25
        fields = fields or ["content"]
        
        if not query or not query.strip():
            return []
        
        results = []
        
        with self.ix.searcher(weighting=BM25F()) as searcher:
            parser = MultifieldParser(fields, self.schema)
            parsed_query = parser.parse(query)
            
            search_results = searcher.search(parsed_query, limit=top_k)
            
            for hit in search_results:
                results.append(BM25Result(
                    doc_id=hit["doc_id"],
                    content=hit["content"],
                    metadata_json=hit.get("metadata_json", "{}"),
                    score=hit.score,
                ))
        
        return results
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific document by ID.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document dict or None if not found
        """
        with self.ix.searcher() as searcher:
            doc = searcher.document(doc_id=doc_id)
            if doc:
                return {
                    "doc_id": doc["doc_id"],
                    "content": doc["content"],
                    "metadata_json": doc.get("metadata_json", "{}"),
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
        
        writer = self.ix.writer()
        
        try:
            deleted = 0
            for doc_id in doc_ids:
                # Delete by unique ID field
                deleted += writer.delete_by_term("doc_id", doc_id)
            
            writer.commit()
            logger.info(f"Deleted {deleted} documents from BM25 index")
            return deleted
            
        except Exception as e:
            writer.cancel()
            logger.error(f"Error deleting documents from BM25 index: {e}")
            raise
    
    def clear(self):
        """Delete all documents and recreate the index."""
        import shutil
        
        # Close current index
        self.ix.close()
        
        # Remove index directory
        index_path = self.index_dir / self.INDEX_NAME
        if index_path.exists():
            shutil.rmtree(str(index_path))
        
        # Recreate
        self._open_or_create_index()
        logger.info("BM25 index cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the BM25 index."""
        return {
            "index_name": self.INDEX_NAME,
            "document_count": self.count,
            "index_directory": str(self.index_dir),
        }


# Global BM25 index instance
bm25_index = BM25Index()

