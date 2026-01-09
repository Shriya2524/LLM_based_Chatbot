"""
Document data models.
Defines data structures for document handling.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class DocumentPage:
    """Represents a single page/section of a document."""
    text: str
    page: int
    source: Optional[str] = None
    metadata: Optional[dict] = None


@dataclass
class QueryResult:
    """Represents the result of a query."""
    answer: str
    primary_page: int
    reference_pages: list
    mode: str
    timestamp: str
