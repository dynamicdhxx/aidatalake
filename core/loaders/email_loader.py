"""Email document loader for .eml and .mbox files."""

from pathlib import Path
from typing import List
from email import policy
from email.parser import BytesParser
import mailbox
import logging
import re

from .base import BaseLoader, Document

logger = logging.getLogger(__name__)


class EmailLoader(BaseLoader):
    """Load documents from email files (.eml, .mbox)."""
    
    SUPPORTED_EXTENSIONS = {".eml", ".mbox"}
    
    def can_load(self, source: str) -> bool:
        """Check if source is an email file."""
        path = Path(source)
        return path.suffix.lower() in self.SUPPORTED_EXTENSIONS and path.exists()
    
    def load(self, source: str) -> List[Document]:
        """
        Load emails from a file.
        
        Args:
            source: Path to .eml or .mbox file
            
        Returns:
            List of Document objects (one per email)
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"Email file not found: {source}")
        
        ext = path.suffix.lower()
        
        if ext == ".eml":
            return self._load_eml(path)
        elif ext == ".mbox":
            return self._load_mbox(path)
        else:
            raise ValueError(f"Unsupported email format: {ext}")
    
    def _load_eml(self, path: Path) -> List[Document]:
        """Load a single .eml file."""
        logger.info(f"Loading email: {path.name}")
        
        try:
            with open(path, "rb") as f:
                msg = BytesParser(policy=policy.default).parse(f)
            
            doc = self._email_to_document(msg, str(path.absolute()))
            if doc:
                return [doc]
            return []
            
        except Exception as e:
            logger.error(f"Error loading email {path}: {e}")
            raise
    
    def _load_mbox(self, path: Path) -> List[Document]:
        """Load emails from an mbox file."""
        logger.info(f"Loading mbox: {path.name}")
        
        documents = []
        
        try:
            mbox = mailbox.mbox(str(path))
            
            for i, msg in enumerate(mbox):
                doc = self._email_to_document(msg, str(path.absolute()), email_index=i)
                if doc:
                    documents.append(doc)
            
            logger.info(f"Loaded {len(documents)} emails from mbox")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading mbox {path}: {e}")
            raise
    
    def _email_to_document(self, msg, source: str, email_index: int = None) -> Document:
        """Convert an email message to a Document."""
        
        # Extract headers
        subject = msg.get("Subject", "(No Subject)")
        sender = msg.get("From", "")
        recipients = msg.get("To", "")
        date = msg.get("Date", "")
        
        # Extract body
        body = self._get_email_body(msg)
        
        if not body.strip():
            logger.warning(f"Empty email body: {subject}")
            return None
        
        # Build content with headers
        content_parts = [
            f"Subject: {subject}",
            f"From: {sender}",
            f"To: {recipients}",
            f"Date: {date}",
            "",
            body.strip()
        ]
        content = "\n".join(content_parts)
        
        metadata = self._create_metadata(
            source=source,
            doc_type="email",
            subject=subject,
            sender=sender,
            recipients=recipients,
            date=date,
        )
        
        if email_index is not None:
            metadata["email_index"] = email_index
        
        return Document(content=content, metadata=metadata)
    
    def _get_email_body(self, msg) -> str:
        """Extract the body text from an email message."""
        
        body_parts = []
        
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition", ""))
                
                # Skip attachments
                if "attachment" in content_disposition:
                    continue
                
                # Prefer plain text
                if content_type == "text/plain":
                    try:
                        text = part.get_content()
                        if isinstance(text, bytes):
                            text = text.decode("utf-8", errors="replace")
                        body_parts.append(text)
                    except Exception:
                        pass
                
                # Fall back to HTML if no plain text
                elif content_type == "text/html" and not body_parts:
                    try:
                        html = part.get_content()
                        if isinstance(html, bytes):
                            html = html.decode("utf-8", errors="replace")
                        # Basic HTML stripping
                        text = re.sub(r"<[^>]+>", " ", html)
                        text = re.sub(r"\s+", " ", text)
                        body_parts.append(text.strip())
                    except Exception:
                        pass
        else:
            # Single part message
            try:
                text = msg.get_content()
                if isinstance(text, bytes):
                    text = text.decode("utf-8", errors="replace")
                body_parts.append(text)
            except Exception:
                body_parts.append(str(msg.get_payload(decode=True) or ""))
        
        return "\n\n".join(body_parts)

