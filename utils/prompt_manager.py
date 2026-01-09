"""
Prompt template manager.
Loads and creates prompts for different query types.
"""
import os
from typing import List
from config import PROMPT_TEMPLATE_FILE


class PromptManager:
    """Manages prompt templates for LLM queries."""
    
    def __init__(self, template_file: str = PROMPT_TEMPLATE_FILE):
        """
        Initialize prompt manager.
        
        Args:
            template_file: Path to prompt template file
        """
        self.instructions = self._load_template(template_file)
    
    def _load_template(self, filename: str) -> str:
        """Load system prompt from file."""
        if not os.path.exists(filename):
            return ""
        
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    
    def create_qa_prompt(self, question: str, context: str, page_numbers: List[int]) -> str:
        """
        Create prompt for question-answering with enhanced structure.
        
        Args:
            question: User's question
            context: Document context
            page_numbers: List of page numbers in context
            
        Returns:
            Formatted prompt string
        """
        # Build context with inline page citations
        context_with_pages = []
        context_parts = context.split('\n\n')  # Assuming chunks are separated
        
        for i, part in enumerate(context_parts):
            if i < len(page_numbers) and page_numbers[i]:
                context_with_pages.append(f"{part} [page:{page_numbers[i]}]")
            else:
                context_with_pages.append(part)
        
        formatted_context = '\n\n'.join(context_with_pages)
        
        return (
            f"{self.instructions}\n\n"
            f"Document Context (with page references):\n{formatted_context}\n\n"
            f"Student Question: {question}\n\n"
            "Provide a comprehensive, well-structured answer with proper headers and citations:\n"
        )
    
    
    def create_summary_prompt(self, context: str) -> str:
        """
        Create prompt for document summarization.
        
        Args:
            context: Document context
            
        Returns:
            Formatted prompt string
        """
        return (
            f"{self.instructions}\n\n"
            "Please provide a comprehensive summary of the following document content:\n\n"
            f"{context}\n\n"
            "Summary:"
        )
