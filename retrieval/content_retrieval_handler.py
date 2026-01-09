"""
Content retrieval handler - Alternative to RAG mode.
Returns exact document excerpts without LLM synthesis.

This mode is useful when:
- User wants verbatim quotes from the document
- High confidence matches are found (lower distance scores)
- Direct evidence is needed without interpretation

Note: This mode is not currently used in the main app (RAG mode is default).
"""
from typing import Dict, Any
from .base_retriever import BaseRetriever
from utils.ollama_client import OllamaClient
from utils.page_tracker import get_primary_and_reference_pages
from config import RETRIEVAL_K


class ContentRetrievalHandler(BaseRetriever):
    """
    Handler for content retrieval without LLM generation.
    
    Returns top-3 most relevant excerpts directly from the document
    without any AI synthesis or interpretation.
    """
    
    def __init__(self):
        """Initialize content retrieval handler with LLM client for relevance checking."""
        self.llm = OllamaClient()
    
    def process_query(self, question: str, vectorstore: Any, k: int = RETRIEVAL_K) -> Dict[str, Any]:
        """
        Process query using content retrieval (no LLM synthesis).
        
        Workflow:
        1. Retrieve top-k chunks from vector store
        2. Check if question is relevant to document
        3. Return top-3 excerpts with relevance labels
        
        Args:
            question: User's question
            vectorstore: ChromaDB vectorstore
            k: Number of chunks to retrieve (default: 10)
            
        Returns:
            Dictionary with:
            - excerpts: Top 3 matches with page, text, and relevance
            - docs: Full document results with scores
            - primary_page: Most relevant page number
            - reference_pages: Additional relevant pages
            - not_relevant: Boolean flag for out-of-scope questions
        """
        # Retrieve relevant documents with similarity scores
        docs_with_scores = vectorstore.similarity_search_with_score(question, k=k)
        
        if not docs_with_scores:
            return {
                "not_relevant": True,
                "message": "No relevant content found in the document."
            }
        
        # Relevance check: Use first 2 chunks as sample
        docs = [doc for doc, score in docs_with_scores]
        sample_context = "\n".join([doc.page_content[:200] for doc in docs[:2]])
        is_relevant = self.llm.check_relevance(question, sample_context)
        
        if not is_relevant:
            return {
                "not_relevant": True,
                "message": "I apologize, but your question doesn't seem to be related to the content of the uploaded document. Please ask questions about the document's content."
            }
        
        # Format top-3 excerpts with relevance scores
        excerpts = []
        for doc, score in docs_with_scores[:3]:  # Top 3 only
            excerpts.append({
                'page': doc.metadata.get('page', 'Unknown'),
                'text': doc.page_content,
                'relevance': self._score_to_relevance(score)
            })
        
        # Get primary and reference pages
        primary_page, reference_pages = get_primary_and_reference_pages(docs_with_scores)
        
        return {
            "excerpts": excerpts,
            "docs": docs_with_scores,
            "primary_page": primary_page,
            "reference_pages": reference_pages,
            "not_relevant": False
        }
    
    def format_response(self, results: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Format content retrieval response for UI display.
        
        Args:
            results: Raw results from process_query
            **kwargs: Additional formatting parameters
            
        Returns:
            Formatted response dictionary with type="content_retrieval"
        """
        return {
            "type": "content_retrieval",
            "excerpts": results.get("excerpts", []),
            "primary_page": results.get("primary_page"),
            "reference_pages": results.get("reference_pages", []),
            "docs": results.get("docs", [])
        }
    
    def _score_to_relevance(self, score: float) -> str:
        """
        Convert similarity distance score to human-readable relevance label.
        
        ChromaDB uses distance metrics where lower = more similar.
        
        Thresholds:
        - < 0.5: High relevance (very similar)
        - 0.5-1.0: Medium relevance (somewhat similar)
        - > 1.0: Low relevance (distant match)
        
        Args:
            score: Distance score from vector similarity search
            
        Returns:
            Relevance label: "High", "Medium", or "Low"
        """
        if score < 0.5:
            return "High"
        elif score < 1.0:
            return "Medium"
        else:
            return "Low"
