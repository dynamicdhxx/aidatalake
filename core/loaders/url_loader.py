"""URL/webpage document loader."""

from typing import List
from urllib.parse import urlparse
import logging
import re

import requests
from bs4 import BeautifulSoup

from .base import BaseLoader, Document

logger = logging.getLogger(__name__)


class URLLoader(BaseLoader):
    """Load documents from web URLs."""
    
    DEFAULT_HEADERS = {
        "User-Agent": "Mozilla/5.0 (compatible; PersonalDataLake/1.0)"
    }
    
    def __init__(self, timeout: int = 30, headers: dict = None):
        """
        Initialize URL loader.
        
        Args:
            timeout: Request timeout in seconds
            headers: Custom headers for requests
        """
        self.timeout = timeout
        self.headers = headers or self.DEFAULT_HEADERS
    
    def can_load(self, source: str) -> bool:
        """Check if source is a valid URL."""
        try:
            result = urlparse(source)
            return all([result.scheme in ("http", "https"), result.netloc])
        except Exception:
            return False
    
    def load(self, source: str) -> List[Document]:
        """
        Load content from a URL.
        
        Args:
            source: URL to load
            
        Returns:
            List containing a single Document with extracted text
        """
        logger.info(f"Loading URL: {source}")
        
        try:
            response = requests.get(
                source,
                headers=self.headers,
                timeout=self.timeout,
                allow_redirects=True
            )
            response.raise_for_status()
            
            # Parse HTML content
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Remove script and style elements
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.decompose()
            
            # Extract title
            title = ""
            if soup.title:
                title = soup.title.string or ""
            
            # Extract main content
            # Try to find main content area
            main_content = (
                soup.find("main") or 
                soup.find("article") or 
                soup.find("div", {"class": re.compile(r"content|main|body", re.I)}) or
                soup.body
            )
            
            if main_content:
                text = main_content.get_text(separator="\n", strip=True)
            else:
                text = soup.get_text(separator="\n", strip=True)
            
            # Clean up whitespace
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = text.strip()
            
            if not text:
                logger.warning(f"No text extracted from URL: {source}")
                return []
            
            # Extract metadata
            parsed_url = urlparse(source)
            
            metadata = self._create_metadata(
                source=source,
                doc_type="url",
                title=title,
                domain=parsed_url.netloc,
                content_length=len(text),
                status_code=response.status_code,
            )
            
            # Add meta description if available
            meta_desc = soup.find("meta", {"name": "description"})
            if meta_desc and meta_desc.get("content"):
                metadata["description"] = meta_desc["content"]
            
            doc = Document(content=text, metadata=metadata)
            
            logger.info(f"Loaded URL: {title or source} ({len(text)} characters)")
            
            return [doc]
            
        except requests.RequestException as e:
            logger.error(f"Error fetching URL {source}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error processing URL {source}: {e}")
            raise

