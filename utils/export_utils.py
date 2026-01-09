"""
Utility functions for exporting Q&A history to different formats.
Supports PDF and DOCX export.
"""
from datetime import datetime
from io import BytesIO
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.platypus import Table, TableStyle


def export_qa_to_docx(qa_history: list, document_name: str = "Document") -> BytesIO:
    """
    Export Q&A history to DOCX format.
    
    Args:
        qa_history: List of Q&A dictionaries with 'question' and 'answer' keys
        document_name: Name of the source document
        
    Returns:
        BytesIO object containing the DOCX file
    """
    # Create document
    doc = Document()
    
    # Add title
    title = doc.add_heading('Q&A History Export', 0)
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    
    # Add metadata
    meta = doc.add_paragraph()
    meta.add_run(f"Document: ").bold = True
    meta.add_run(f"{document_name}\n")
    meta.add_run(f"Exported: ").bold = True
    meta.add_run(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    meta.add_run(f"Total Q&A Pairs: ").bold = True
    meta.add_run(f"{len(qa_history)}")
    
    doc.add_paragraph()  # Spacing
    
    # Add each Q&A pair
    for idx, qa in enumerate(qa_history, 1):
        # Question
        q_para = doc.add_paragraph()
        q_run = q_para.add_run(f"Q{idx}: {qa['question']}")
        q_run.bold = True
        q_run.font.size = Pt(11)
        q_run.font.color.rgb = RGBColor(0, 102, 204)  # Blue
        
        # Answer
        a_para = doc.add_paragraph()
        a_run = a_para.add_run(f"A{idx}: ")
        a_run.bold = True
        a_run.font.size = Pt(11)
        a_run.font.color.rgb = RGBColor(76, 175, 80)  # Green
        
        a_text = a_para.add_run(qa['answer'])
        a_text.font.size = Pt(10)
        
        # Add page reference if available
        if qa.get('primary_page'):
            ref_para = doc.add_paragraph()
            ref_run = ref_para.add_run(f"   📍 Source: Page/Slide {qa['primary_page']}")
            ref_run.italic = True
            ref_run.font.size = Pt(9)
            ref_run.font.color.rgb = RGBColor(128, 128, 128)  # Gray
        
        # Add spacing between Q&A pairs
        doc.add_paragraph()
    
    # Save to BytesIO
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    
    return buffer


def export_qa_to_pdf(qa_history: list, document_name: str = "Document") -> BytesIO:
    """
    Export Q&A history to PDF format.
    
    Args:
        qa_history: List of Q&A dictionaries with 'question' and 'answer' keys
        document_name: Name of the source document
        
    Returns:
        BytesIO object containing the PDF file
    """
    # Create PDF buffer
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                          rightMargin=72, leftMargin=72,
                          topMargin=72, bottomMargin=18)
    
    # Container for PDF elements
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    
    # Title style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a237e'),
        spaceAfter=30,
        alignment=1  # Center
    )
    
    # Question style
    question_style = ParagraphStyle(
        'Question',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor('#0066cc'),
        fontName='Helvetica-Bold',
        spaceAfter=6
    )
    
    # Answer style
    answer_style = ParagraphStyle(
        'Answer',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.black,
        spaceAfter=6,
        leftIndent=20
    )
    
    # Reference style
    reference_style = ParagraphStyle(
        'Reference',
        parent=styles['Normal'],
        fontSize=9,
        textColor=colors.gray,
        fontName='Helvetica-Oblique',
        leftIndent=20,
        spaceAfter=12
    )
    
    # Add title
    elements.append(Paragraph("Q&A History Export", title_style))
    elements.append(Spacer(1, 12))
    
    # Add metadata table
    metadata = [
        ['Document:', document_name],
        ['Exported:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        ['Total Q&A Pairs:', str(len(qa_history))]
    ]
    
    meta_table = Table(metadata, colWidths=[1.5*inch, 4*inch])
    meta_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#424242')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    
    elements.append(meta_table)
    elements.append(Spacer(1, 20))
    
    # Add horizontal line
    elements.append(Paragraph("<hr/>", styles['Normal']))
    elements.append(Spacer(1, 12))
    
    # Add each Q&A pair
    for idx, qa in enumerate(qa_history, 1):
        # Question
        question_text = f"<b>Q{idx}:</b> {qa['question']}"
        elements.append(Paragraph(question_text, question_style))
        
        # Answer
        answer_text = f"<b>A{idx}:</b> {qa['answer']}"
        # Escape HTML special characters in answer
        answer_text = answer_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        # Re-add the bold tag for the answer label
        answer_text = answer_text.replace('&lt;b&gt;A' + str(idx) + ':&lt;/b&gt;', f'<b>A{idx}:</b>')
        
        elements.append(Paragraph(answer_text, answer_style))
        
        # Add page reference if available
        if qa.get('primary_page'):
            ref_text = f"📍 Source: Page/Slide {qa['primary_page']}"
            elements.append(Paragraph(ref_text, reference_style))
        
        elements.append(Spacer(1, 12))
        
        # Add page break every 3 Q&A pairs for better readability
        if idx % 3 == 0 and idx < len(qa_history):
            elements.append(PageBreak())
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    
    return buffer


def get_export_filename(format_type: str, document_name: str = "Document") -> str:
    """
    Generate filename for export.
    
    Args:
        format_type: 'pdf' or 'docx'
        document_name: Name of the source document
        
    Returns:
        Filename string
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    clean_doc_name = document_name.replace(' ', '_').replace('.', '_')
    return f"QA_History_{clean_doc_name}_{timestamp}.{format_type}"
