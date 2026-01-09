"""
Page tracking utilities.
Identifies primary source pages and references based on relevance scores.
"""
from typing import List, Tuple, Optional
from config import PRIMARY_PAGE_THRESHOLD


def get_primary_and_reference_pages(docs_with_scores: List[Tuple], 
                                   threshold: float = PRIMARY_PAGE_THRESHOLD) -> Tuple[Optional[int], List[int]]:
    """
    Extract primary source page and additional reference pages.
    
    Args:
        docs_with_scores: List of (document, score) tuples from similarity search
        threshold: Threshold for including reference pages
        
    Returns:
        Tuple of (primary_page, reference_pages list)
    """
    if not docs_with_scores:
        return None, []
    
    # Sort by score (lower is better for distance metrics)
    sorted_docs = sorted(docs_with_scores, key=lambda x: x[1])
    
    # Primary source is the best match
    primary_page = sorted_docs[0][0].metadata.get('page', 'Unknown')
    primary_score = sorted_docs[0][1]
    
    # Get reference pages within threshold
    reference_pages = set()
    for doc, score in sorted_docs[1:]:
        # If score is close to primary, include as reference
        if abs(score - primary_score) <= threshold:
            page = doc.metadata.get('page')
            if page and page != primary_page:
                reference_pages.add(page)
    
    return primary_page, sorted(reference_pages)
