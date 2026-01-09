"""
Document text extractors for multiple file formats.
Supports PDF, DOCX, PPTX, and TXT files.
"""
from typing import List, Dict
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation


def extract_text_from_pdf(file_path: str) -> List[Dict[str, any]]:
    """
    Extract text from PDF with page numbers.
    
    Args:
        file_path: Path to PDF file
        
    Returns:
        List of dicts with 'text' and 'page' keys
    """
    reader = PdfReader(file_path)
    pages_content = []
    
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages_content.append({
                "text": page_text,
                "page": page_num
            })
    
    return pages_content


def extract_text_from_docx(file_path: str) -> List[Dict[str, any]]:
    """
    Extract text from DOCX files.
    
    Args:
        file_path: Path to DOCX file
        
    Returns:
        List of dicts with 'text' and 'page' keys
    """
    doc = DocxDocument(file_path)
    full_text = []
    
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    
    if full_text:
        return [{
            "text": "\n".join(full_text),
            "page": 1
        }]
    
    return []


def extract_text_from_pptx(file_path: str) -> List[Dict[str, any]]:
    """
    Extract text from PowerPoint files.
    
    Args:
        file_path: Path to PPTX file
        
    Returns:
        List of dicts with 'text' and 'page' keys
    """
    prs = Presentation(file_path)
    pages_content = []
    
    for slide_num, slide in enumerate(prs.slides, start=1):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text)
        
        if slide_text:
            pages_content.append({
                "text": "\n".join(slide_text),
                "page": slide_num
            })
    
    return pages_content


def extract_text_from_txt(file_path: str) -> List[Dict[str, any]]:
    """
    Extract text from TXT files.
    
    Args:
        file_path: Path to TXT file
        
    Returns:
        List of dicts with 'text' and 'page' keys
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    
    return [{"text": text, "page": 1}]


def extract_text_with_metadata(file_path: str, file_type: str) -> List[Dict[str, any]]:
    """
    Extract text based on file type.
    
    Args:
        file_path: Path to document file
        file_type: File extension (pdf, docx, pptx, txt)
        
    Returns:
        List of dicts with 'text' and 'page' keys
        
    Raises:
        ValueError: If file type is not supported
    """
    extractors = {
        "pdf": extract_text_from_pdf,
        "docx": extract_text_from_docx,
        "pptx": extract_text_from_pptx,
        "txt": extract_text_from_txt
    }
    
    if file_type not in extractors:
        raise ValueError(f"Unsupported file type: {file_type}")
    
    return extractors[file_type](file_path)
