"""Plain text and markdown document loader."""

from pathlib import Path
from typing import List
import logging

from .base import BaseLoader, Document

logger = logging.getLogger(__name__)


class TextLoader(BaseLoader):
    """Load plain text and markdown files."""
    
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".text"}
    
    def __init__(self, encoding: str = "utf-8"):
        """
        Initialize text loader.
        
        Args:
            encoding: File encoding to use
        """
        self.encoding = encoding
    
    def can_load(self, source: str) -> bool:
        """Check if source is a supported text file."""
        path = Path(source)
        return path.suffix.lower() in self.SUPPORTED_EXTENSIONS and path.exists()
    
    def load(self, source: str) -> List[Document]:
        """
        Load a text file.
        
        Args:
            source: Path to text file
            
        Returns:
            List containing a single Document
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {source}")
        
        logger.info(f"Loading text file: {path.name}")
        
        try:
            content = path.read_text(encoding=self.encoding)
            
            if not content.strip():
                logger.warning(f"Empty text file: {source}")
                return []
            
            # Determine doc type from extension
            ext = path.suffix.lower()
            doc_type = "markdown" if ext in {".md", ".markdown"} else "text"
            
            metadata = self._create_metadata(
                source=str(path.absolute()),
                doc_type=doc_type,
                filename=path.name,
                file_size=path.stat().st_size,
                encoding=self.encoding,
            )
            
            doc = Document(content=content.strip(), metadata=metadata)
            
            logger.info(f"Loaded text file: {path.name} ({len(content)} characters)")
            
            return [doc]
            
        except UnicodeDecodeError:
            # Try fallback encodings
            for fallback in ["latin-1", "cp1252"]:
                try:
                    content = path.read_text(encoding=fallback)
                    logger.warning(f"Used fallback encoding {fallback} for {source}")
                    
                    metadata = self._create_metadata(
                        source=str(path.absolute()),
                        doc_type="text",
                        filename=path.name,
                        file_size=path.stat().st_size,
                        encoding=fallback,
                    )
                    
                    return [Document(content=content.strip(), metadata=metadata)]
                except UnicodeDecodeError:
                    continue
            
            raise ValueError(f"Could not decode file {source} with any supported encoding")
        except Exception as e:
            logger.error(f"Error loading text file {source}: {e}")
            raise

