"""
Abstract base class for retrieval strategies.
Defines the interface that all retrieval handlers must implement.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseRetriever(ABC):
    """Abstract base class for document retrieval strategies."""
    
    @abstractmethod
    def process_query(self, question: str, vectorstore: Any, **kwargs) -> Dict[str, Any]:
        """
        Process a user query and return results.
        
        Args:
            question: User's question
            vectorstore: ChromaDB vectorstore instance
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing results
        """
        pass
    
    @abstractmethod
    def format_response(self, results: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Format results for display.
        
        Args:
            results: Raw results from process_query
            **kwargs: Additional formatting parameters
            
        Returns:
            Formatted response dictionary
        """
        pass
