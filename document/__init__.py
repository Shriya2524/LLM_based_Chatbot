"""
Document processing module.
Handles text extraction and indexing for various document formats.
"""
from .extractors import extract_text_with_metadata
from .indexer import create_chromadb_index

__all__ = ['extract_text_with_metadata', 'create_chromadb_index']
