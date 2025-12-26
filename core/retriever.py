"""Hybrid retriever combining BM25 and vector similarity search."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import logging
import json

from .config import settings
from .store import vector_store, SearchResult
from .bm25_index import bm25_index, BM25Result

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Represents a hybrid retrieval result."""
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    combined_score: float = 0.0
    retrieval_sources: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata,
            "vector_score": self.vector_score,
            "bm25_score": self.bm25_score,
            "combined_score": self.combined_score,
            "retrieval_sources": self.retrieval_sources,
        }


class HybridRetriever:
    """
    Hybrid retriever that combines BM25 lexical search with
    dense vector similarity search for better retrieval quality.
    
    Uses Reciprocal Rank Fusion (RRF) or weighted combination
    to merge results from both retrieval methods.
    """
    
    def __init__(
        self,
        alpha: float = None,
        top_k_vectors: int = None,
        top_k_bm25: int = None,
        use_rrf: bool = True,
        rrf_k: int = 60,
    ):
        """
        Initialize the hybrid retriever.
        
        Args:
            alpha: Weight for vector similarity (0-1). Higher = more vector weight.
            top_k_vectors: Number of results from vector search
            top_k_bm25: Number of results from BM25 search
            use_rrf: Use Reciprocal Rank Fusion for combining results
            rrf_k: RRF parameter (typically 60)
        """
        self.alpha = alpha if alpha is not None else settings.hybrid_alpha
        self.top_k_vectors = top_k_vectors or settings.top_k_vectors
        self.top_k_bm25 = top_k_bm25 or settings.top_k_bm25
        self.use_rrf = use_rrf
        self.rrf_k = rrf_k
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        vector_filter: Dict[str, Any] = None,
    ) -> List[RetrievalResult]:
        """
        Perform hybrid retrieval combining BM25 and vector search.
        
        Args:
            query: Query text
            top_k: Number of final results to return
            vector_filter: Optional filter for vector search
            
        Returns:
            List of RetrievalResult objects sorted by combined score
        """
        top_k = top_k or max(self.top_k_vectors, self.top_k_bm25)
        
        logger.info(f"Hybrid retrieval for: {query[:50]}...")
        
        # Get results from both sources
        vector_results = self._vector_search(query, vector_filter)
        bm25_results = self._bm25_search(query)
        
        logger.info(f"Vector results: {len(vector_results)}, BM25 results: {len(bm25_results)}")
        
        # Combine results
        if self.use_rrf:
            combined = self._combine_rrf(vector_results, bm25_results)
        else:
            combined = self._combine_weighted(vector_results, bm25_results)
        
        # Sort by combined score and limit
        combined.sort(key=lambda x: x.combined_score, reverse=True)
        
        return combined[:top_k]
    
    def retrieve_vector_only(
        self,
        query: str,
        top_k: int = None,
        filter: Dict[str, Any] = None,
    ) -> List[RetrievalResult]:
        """Retrieve using only vector similarity."""
        top_k = top_k or self.top_k_vectors
        
        vector_results = self._vector_search(query, filter)
        
        results = []
        for vr in vector_results[:top_k]:
            results.append(RetrievalResult(
                doc_id=vr.doc_id,
                content=vr.content,
                metadata=vr.metadata,
                vector_score=vr.score,
                combined_score=vr.score,
                retrieval_sources=["vector"],
            ))
        
        return results
    
    def retrieve_bm25_only(
        self,
        query: str,
        top_k: int = None,
    ) -> List[RetrievalResult]:
        """Retrieve using only BM25 lexical search."""
        top_k = top_k or self.top_k_bm25
        
        bm25_results = self._bm25_search(query)
        
        results = []
        for br in bm25_results[:top_k]:
            metadata = json.loads(br.metadata_json) if br.metadata_json else {}
            results.append(RetrievalResult(
                doc_id=br.doc_id,
                content=br.content,
                metadata=metadata,
                bm25_score=br.score,
                combined_score=br.score,
                retrieval_sources=["bm25"],
            ))
        
        return results
    
    def _vector_search(
        self,
        query: str,
        filter: Dict[str, Any] = None,
    ) -> List[SearchResult]:
        """Perform vector similarity search."""
        try:
            return vector_store.search(
                query=query,
                top_k=self.top_k_vectors,
                where=filter,
            )
        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return []
    
    def _bm25_search(self, query: str) -> List[BM25Result]:
        """Perform BM25 lexical search."""
        try:
            return bm25_index.search(
                query=query,
                top_k=self.top_k_bm25,
            )
        except Exception as e:
            logger.error(f"BM25 search error: {e}")
            return []
    
    def _combine_rrf(
        self,
        vector_results: List[SearchResult],
        bm25_results: List[BM25Result],
    ) -> List[RetrievalResult]:
        """
        Combine results using Reciprocal Rank Fusion.
        
        RRF score = sum(1 / (k + rank)) for each ranking list
        """
        doc_scores: Dict[str, Dict[str, Any]] = {}
        
        # Process vector results
        for rank, vr in enumerate(vector_results, start=1):
            if vr.doc_id not in doc_scores:
                doc_scores[vr.doc_id] = {
                    "content": vr.content,
                    "metadata": vr.metadata,
                    "vector_score": vr.score,
                    "bm25_score": 0.0,
                    "rrf_score": 0.0,
                    "sources": [],
                }
            doc_scores[vr.doc_id]["rrf_score"] += 1 / (self.rrf_k + rank)
            doc_scores[vr.doc_id]["vector_score"] = vr.score
            doc_scores[vr.doc_id]["sources"].append("vector")
        
        # Process BM25 results
        for rank, br in enumerate(bm25_results, start=1):
            if br.doc_id not in doc_scores:
                metadata = json.loads(br.metadata_json) if br.metadata_json else {}
                doc_scores[br.doc_id] = {
                    "content": br.content,
                    "metadata": metadata,
                    "vector_score": 0.0,
                    "bm25_score": br.score,
                    "rrf_score": 0.0,
                    "sources": [],
                }
            doc_scores[br.doc_id]["rrf_score"] += 1 / (self.rrf_k + rank)
            doc_scores[br.doc_id]["bm25_score"] = br.score
            if "bm25" not in doc_scores[br.doc_id]["sources"]:
                doc_scores[br.doc_id]["sources"].append("bm25")
        
        # Create result objects
        results = []
        for doc_id, data in doc_scores.items():
            results.append(RetrievalResult(
                doc_id=doc_id,
                content=data["content"],
                metadata=data["metadata"],
                vector_score=data["vector_score"],
                bm25_score=data["bm25_score"],
                combined_score=data["rrf_score"],
                retrieval_sources=list(set(data["sources"])),
            ))
        
        return results
    
    def _combine_weighted(
        self,
        vector_results: List[SearchResult],
        bm25_results: List[BM25Result],
    ) -> List[RetrievalResult]:
        """
        Combine results using weighted score combination.
        
        combined = alpha * vector_score + (1 - alpha) * normalized_bm25_score
        """
        doc_scores: Dict[str, Dict[str, Any]] = {}
        
        # Normalize BM25 scores to 0-1 range
        max_bm25 = max([br.score for br in bm25_results], default=1.0) or 1.0
        
        # Process vector results
        for vr in vector_results:
            if vr.doc_id not in doc_scores:
                doc_scores[vr.doc_id] = {
                    "content": vr.content,
                    "metadata": vr.metadata,
                    "vector_score": vr.score,
                    "bm25_score": 0.0,
                    "sources": [],
                }
            doc_scores[vr.doc_id]["vector_score"] = vr.score
            doc_scores[vr.doc_id]["sources"].append("vector")
        
        # Process BM25 results
        for br in bm25_results:
            normalized_score = br.score / max_bm25
            
            if br.doc_id not in doc_scores:
                metadata = json.loads(br.metadata_json) if br.metadata_json else {}
                doc_scores[br.doc_id] = {
                    "content": br.content,
                    "metadata": metadata,
                    "vector_score": 0.0,
                    "bm25_score": normalized_score,
                    "sources": [],
                }
            else:
                doc_scores[br.doc_id]["bm25_score"] = normalized_score
            
            if "bm25" not in doc_scores[br.doc_id]["sources"]:
                doc_scores[br.doc_id]["sources"].append("bm25")
        
        # Calculate combined scores
        results = []
        for doc_id, data in doc_scores.items():
            combined = (
                self.alpha * data["vector_score"] +
                (1 - self.alpha) * data["bm25_score"]
            )
            
            results.append(RetrievalResult(
                doc_id=doc_id,
                content=data["content"],
                metadata=data["metadata"],
                vector_score=data["vector_score"],
                bm25_score=data["bm25_score"],
                combined_score=combined,
                retrieval_sources=list(set(data["sources"])),
            ))
        
        return results


# Global retriever instance
hybrid_retriever = HybridRetriever()

