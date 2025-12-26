"""PDF document loader using pypdf."""

from pathlib import Path
from typing import List
import logging

from pypdf import PdfReader

from .base import BaseLoader, Document

logger = logging.getLogger(__name__)


class PDFLoader(BaseLoader):
    """Load documents from PDF files."""
    
    SUPPORTED_EXTENSIONS = {".pdf"}
    
    def can_load(self, source: str) -> bool:
        """Check if source is a PDF file."""
        path = Path(source)
        return path.suffix.lower() in self.SUPPORTED_EXTENSIONS and path.exists()
    
    def load(self, source: str) -> List[Document]:
        """
        Load a PDF file and extract text from all pages.
        
        Args:
            source: Path to PDF file
            
        Returns:
            List of Document objects (one per page or combined)
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {source}")
        
        logger.info(f"Loading PDF: {path.name}")
        
        try:
            reader = PdfReader(str(path))
            documents = []
            
            # Extract text from each page
            all_text = []
            page_texts = []
            
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    page_texts.append({
                        "page": page_num,
                        "text": text.strip()
                    })
                    all_text.append(text.strip())
            
            if not all_text:
                logger.warning(f"No text extracted from PDF: {source}")
                return []
            
            # Create a single document with all content
            combined_text = "\n\n".join(all_text)
            
            metadata = self._create_metadata(
                source=str(path.absolute()),
                doc_type="pdf",
                filename=path.name,
                total_pages=len(reader.pages),
                pages_with_text=len(page_texts),
            )
            
            doc = Document(content=combined_text, metadata=metadata)
            documents.append(doc)
            
            logger.info(f"Loaded PDF with {len(reader.pages)} pages, {len(combined_text)} characters")
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading PDF {source}: {e}")
            raise

