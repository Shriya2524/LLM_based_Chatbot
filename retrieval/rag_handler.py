"""
RAG (Retrieval-Augmented Generation) handler.
Generates synthesized answers using LLM based on retrieved context.
"""
from typing import Dict, Any
from .base_retriever import BaseRetriever
from utils.ollama_client import OllamaClient
from utils.prompt_manager import PromptManager
from utils.page_tracker import get_primary_and_reference_pages
from config import RETRIEVAL_K, CONFIDENCE_THRESHOLD


class RAGHandler(BaseRetriever):
    """Handler for RAG-based question answering."""
    
    def __init__(self):
        """Initialize RAG handler with LLM client and prompt manager."""
        self.llm = OllamaClient()
        self.prompt_manager = PromptManager()
    
    def process_query(self, question: str, vectorstore: Any, k: int = RETRIEVAL_K, threshold: float = None) -> Dict[str, Any]:
        """
        Process query with smart excerpt filtering based on 85% confidence threshold.
        
        Logic:
        - m = number of excerpts with confidence >= 85%
        - If m > 3: show top 3
        - If m <= 3: show all m excerpts
        
        Args:
            question: User's question
            vectorstore: ChromaDB vectorstore
            k: Number of chunks to retrieve
            threshold: Confidence threshold override (uses CONFIDENCE_THRESHOLD if None)
            
        Returns:
            Dictionary with answer, docs, metadata, and filtered excerpts
        """
        # Use provided threshold or default from config
        if threshold is None:
            threshold = CONFIDENCE_THRESHOLD
        
        # Retrieve relevant documents with scores
        docs_with_scores = vectorstore.similarity_search_with_score(question, k=k)
        
        if not docs_with_scores:
            return {
                "not_relevant": True,
                "message": "No relevant content found in the document."
            }
        
        # Extract documents and context
        docs = [doc for doc, score in docs_with_scores]
        context = self._build_context(docs)
        
        # Check relevance
        is_relevant = self.llm.check_relevance(question, context)
        
        if not is_relevant:
            return {
                "not_relevant": True,
                "message": "I apologize, but your question doesn't seem to be related to the content of the uploaded document. Please ask questions about the document's content."
            }
        
        # Convert distance scores to confidence percentages
        excerpts_with_confidence = []
        for doc, score in docs_with_scores:
            confidence_pct = self._distance_to_confidence_percentage(score)
            excerpts_with_confidence.append({
                'page': doc.metadata.get('page', 'Unknown'),
                'text': doc.page_content,
                'score': score,
                'confidence': confidence_pct
            })
        
        # Filter excerpts with confidence >= 85%
        high_confidence_excerpts = [e for e in excerpts_with_confidence if e['confidence'] >= 85.0]
        
        # Apply logic: if m > 3, show top 3; else show all
        m = len(high_confidence_excerpts)
        if m > 3:
            filtered_excerpts = high_confidence_excerpts[:3]
        else:
            filtered_excerpts = high_confidence_excerpts
        
        # Get best match score
        best_score = docs_with_scores[0][1]
        best_confidence = excerpts_with_confidence[0]['confidence']
        
        # Decide mode based on confidence threshold
        use_content_retrieval = best_score < threshold
        
        if use_content_retrieval:
            # Get primary and reference pages
            primary_page, reference_pages = get_primary_and_reference_pages(docs_with_scores)
            
            return {
                "mode": "content_retrieval",
                "answer": f"Found high-confidence matches (≥85%). Showing {'top 3' if m > 3 else 'all'} excerpts below.",
                "excerpts": filtered_excerpts,
                "docs": docs_with_scores,
                "primary_page": primary_page,
                "reference_pages": reference_pages,
                "not_relevant": False,
                "confidence_score": best_confidence
            }
        else:
            # LOW CONFIDENCE: Use RAG (generate synthesized answer)
            # Generate answer
            if self._is_summary_question(question):
                prompt = self.prompt_manager.create_summary_prompt(context)
            else:
                page_numbers = [doc.metadata.get('page') for doc in docs]
                prompt = self.prompt_manager.create_qa_prompt(question, context, page_numbers)
            
            answer = self.llm.generate(prompt)
            
            # Get primary and reference pages
            primary_page, reference_pages = get_primary_and_reference_pages(docs_with_scores)
            
            return {
                "mode": "rag",
                "answer": answer,
                "excerpts": filtered_excerpts,  # Include excerpts for RAG mode too
                "docs": docs_with_scores,
                "primary_page": primary_page,
                "reference_pages": reference_pages,
                "not_relevant": False,
                "confidence_score": best_confidence
            }
    
    def _distance_to_confidence_percentage(self, distance: float) -> float:
        """
        Convert distance score to confidence percentage.
        Lower distance = higher confidence.
        
        Using formula: confidence% = 100 * (1 / (1 + distance))
        
        Examples:
        - distance 0.0 → 100%
        - distance 0.2 → 83.3%
        - distance 0.5 → 66.7%
        - distance 1.0 → 50%
        """
        confidence = 100.0 * (1.0 / (1.0 + distance))
        return round(confidence, 1)
    
    def format_response(self, results: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Format RAG response for display."""
        return {
            "type": "rag",
            "answer": results.get("answer", ""),
            "primary_page": results.get("primary_page"),
            "reference_pages": results.get("reference_pages", []),
            "docs": results.get("docs", [])
        }
    
    def _build_context(self, docs: list) -> str:
        """Build context string from documents with page numbers."""
        formatted_parts = []
        for doc in docs:
            page_num = doc.metadata.get('page', 'Unknown')
            content = doc.page_content
            formatted_parts.append(f"[Page {page_num}]\n{content}")
        
        return "\n\n".join(formatted_parts)
    
    def _is_summary_question(self, question: str) -> bool:
        """Check if question is asking for a summary."""
        keywords = [
            "summary", "summarize", "overview", "main points", "abstract",
            "brief", "explain shortly", "highlights", "recap", "key insights",
            "outline", "conclusion", "gist", "tl;dr"
        ]
        return any(k in question.lower() for k in keywords)
    
    def _score_to_relevance(self, score: float) -> str:
        """Convert similarity score to human-readable relevance."""
        if score < 0.5:
            return "High"
        elif score < 1.0:
            return "Medium"
        else:
            return "Low"
