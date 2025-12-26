"""Base loader interface and Document model."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
import hashlib


@dataclass
class Document:
    """Represents a document with content and metadata."""
    
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None
    
    def __post_init__(self):
        """Generate doc_id if not provided."""
        if self.doc_id is None:
            # Create deterministic ID from content hash
            content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]
            self.doc_id = f"doc_{content_hash}"
        
        # Add timestamp if not present
        if "ingested_at" not in self.metadata:
            self.metadata["ingested_at"] = datetime.now().isoformat()
    
    @property
    def source(self) -> str:
        """Get the source of the document."""
        return self.metadata.get("source", "unknown")
    
    @property
    def doc_type(self) -> str:
        """Get the document type."""
        return self.metadata.get("doc_type", "unknown")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata,
        }


class BaseLoader(ABC):
    """Abstract base class for document loaders."""
    
    @abstractmethod
    def load(self, source: str) -> List[Document]:
        """
        Load documents from a source.
        
        Args:
            source: Path to file, URL, or other source identifier
            
        Returns:
            List of Document objects
        """
        pass
    
    @abstractmethod
    def can_load(self, source: str) -> bool:
        """
        Check if this loader can handle the given source.
        
        Args:
            source: Path or URL to check
            
        Returns:
            True if this loader can handle the source
        """
        pass
    
    def _create_metadata(self, source: str, **kwargs) -> Dict[str, Any]:
        """Create base metadata for a document."""
        return {
            "source": source,
            "loader": self.__class__.__name__,
            **kwargs,
        }

