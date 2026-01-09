"""
Main Streamlit application - Clean UI with Chat History Left, PDF Right
"""

import os

# Disable ChromaDB telemetry before any imports
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["DO_NOT_TRACK"] = "1"

# Monkey-patch ChromaDB telemetry to prevent '_type' errors
try:
    from chromadb.telemetry.product.posthog import Posthog
    
    # Replace capture method to do nothing
    def noop_capture(self, *args, **kwargs):
        pass
    
    Posthog.capture = noop_capture
    
    # Also patch send method if it exists
    if hasattr(Posthog, 'send'):
        Posthog.send = noop_capture
        
except:
    pass  # If patching fails, continue anyway

# Additional monkey-patch for Collection._type issue
try:
    import chromadb
    from chromadb.api.models.Collection import Collection
    
    # Add _type property if it doesn't exist
    if not hasattr(Collection, '_type'):
        Collection._type = property(lambda self: 'Collection')
        
except:
    pass  # If patching fails, continue anyway

import streamlit as st
from datetime import datetime
import streamlit.components.v1 as components
import html as html_lib
import json

# Import configuration
from config import SESSION_KEYS, CONFIDENCE_THRESHOLD

# Import document modules
from document.extractors import extract_text_with_metadata
from document.indexer import create_chromadb_index

# Import retrieval handler
from retrieval.rag_handler import RAGHandler

# Import utilities
from utils.ollama_client import OllamaClient
from utils.export_utils import export_qa_to_pdf, export_qa_to_docx, get_export_filename

# Try to import PDF viewer
try:
    from streamlit_pdf_viewer import pdf_viewer
    PDF_VIEWER_AVAILABLE = True
except ImportError:
    PDF_VIEWER_AVAILABLE = False

# ============================================================================
# HEALTH CHECK FUNCTIONS
# ============================================================================
def check_ollama_availability():
    """Check if Ollama is available and the model exists."""
    try:
        client = OllamaClient()
        if not client.check_availability():
            st.error("🚨 **Ollama is not running!**")
            st.info("Please start Ollama by running `ollama serve` in a terminal.")
            return False
        
        if not client.check_model_exists():
            st.warning(f"⚠️ **Model '{client.model_name}' not found!**")
            st.info(f"Pull the model by running: `ollama pull {client.model_name}`")
            return False
        
        return True
    except Exception as e:
        st.error(f"Error checking Ollama: {str(e)}")
        return False

def verify_embedding_model():
    """Verify embedding model is available."""
    try:
        from sentence_transformers import SentenceTransformer
        from config import EMBEDDING_MODEL
        
        with st.spinner(f"Verifying embedding model '{EMBEDDING_MODEL}'..."):
            # This will download the model if not present
            _ = SentenceTransformer(EMBEDDING_MODEL)
        return True
    except Exception as e:
        st.error(f"Failed to load embedding model: {str(e)}")
        st.info("The model will be downloaded automatically on first use if you have internet connection.")
        return False

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS FOR CLEAN UI
# ============================================================================
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Adjust padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 0rem;
    }
    
    /* Chat messages container */
    .chat-container {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        height: 600px;
        overflow-y: auto;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    /* PDF viewer container */
    .pdf-container {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 10px;
        background: #f9f9f9;
        height: 700px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
def initialize_session_state():
    """Initialize session state variables."""
    if SESSION_KEYS["qa_history"] not in st.session_state:
        st.session_state[SESSION_KEYS["qa_history"]] = []
    if SESSION_KEYS["vectorstore"] not in st.session_state:
        st.session_state[SESSION_KEYS["vectorstore"]] = None
    if SESSION_KEYS["doc_loaded"] not in st.session_state:
        st.session_state[SESSION_KEYS["doc_loaded"]] = False
    if SESSION_KEYS["current_file"] not in st.session_state:
        st.session_state[SESSION_KEYS["current_file"]] = None
    if "file_path" not in st.session_state:
        st.session_state.file_path = None
    if "file_type" not in st.session_state:
        st.session_state.file_type = None
    if "file_content" not in st.session_state:
        st.session_state.file_content = None

def reset_session_state():
    """Reset all session state variables."""
    st.session_state[SESSION_KEYS["qa_history"]] = []
    st.session_state[SESSION_KEYS["vectorstore"]] = None
    st.session_state[SESSION_KEYS["doc_loaded"]] = False
    st.session_state[SESSION_KEYS["current_file"]] = None
    st.session_state.file_path = None
    st.session_state.file_type = None
    st.session_state.file_content = None

# ============================================================================
# SIDEBAR - FILE UPLOAD
# ============================================================================
def render_sidebar():
    """Render compact sidebar with document upload for multiple file types."""
    with st.sidebar:
        st.markdown("### 📄 Document Upload")
        
        uploaded_file = st.file_uploader(
            "Choose a document file",
            type=["pdf", "docx", "pptx", "txt"],
            help="Supports PDF, Word (DOCX), PowerPoint (PPTX), and Text files",
            label_visibility="collapsed"
        )
        
        # Check if document was closed
        if uploaded_file is None and st.session_state[SESSION_KEYS["current_file"]] is not None:
            st.info("Document closed. Resetting...")
            reset_session_state()
            st.rerun()
        
        if uploaded_file:
            file_extension = uploaded_file.name.split(".")[-1].lower()
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            file_size_mb = uploaded_file.size / (1024 * 1024)
            
            # Check if new file
            if st.session_state[SESSION_KEYS["current_file"]] != file_id:
                reset_session_state()
                st.session_state[SESSION_KEYS["current_file"]] = file_id
            
            # Show file info
            st.success(f"✅ {uploaded_file.name}")
            st.caption(f"Size: {file_size_mb:.2f} MB")
            
            # Process document
            temp_path = f"temp.{file_extension}"
            
            if not st.session_state[SESSION_KEYS["doc_loaded"]]:
                try:
                    # Save file temporarily
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Store file info for preview
                    st.session_state.file_path = temp_path
                    st.session_state.file_type = file_extension
                    
                    with st.spinner(f"Processing {file_extension.upper()}..."):
                        try:
                            pages_content = extract_text_with_metadata(temp_path, file_extension)
                            
                            # Store extracted content for preview
                            st.session_state.file_content = pages_content
                            
                            st.session_state[SESSION_KEYS["vectorstore"]] = create_chromadb_index(pages_content)
                            st.session_state[SESSION_KEYS["doc_loaded"]] = True
                            st.success("✅ Ready!")
                        except Exception as e:
                            st.error(f"❌ Error processing document: {str(e)}")
                            # Clean up temp file on error
                            if os.path.exists(temp_path):
                                try:
                                    os.remove(temp_path)
                                except:
                                    pass
                            raise
                
                except Exception as e:
                    st.error(f"Failed to process document: {str(e)}")
                    return None
            
            # Status indicator
            st.markdown("---")
            st.markdown("**📊 Steps Conducted**")
            st.markdown(f"✅ {file_extension.upper()} Loaded")
            st.markdown("✅ Vector DB Ready")
            
            # History count
            qa_count = len(st.session_state[SESSION_KEYS["qa_history"]])
            if qa_count > 0:
                st.markdown(f"💬 {qa_count} Questions Asked")
            
            # Performance controls
            st.markdown("---")

            # Export buttons (only show if there's history)
            if qa_count > 0:
                st.markdown("**📥 Export Chat History**")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Export to PDF
                    if st.button("📄 PDF", use_container_width=True):
                        try:
                            doc_name = uploaded_file.name if uploaded_file else "Document"
                            pdf_buffer = export_qa_to_pdf(
                                st.session_state[SESSION_KEYS["qa_history"]], 
                                doc_name
                            )
                            filename = get_export_filename("pdf", doc_name)
                            
                            st.download_button(
                                label="⬇️ Download PDF",
                                data=pdf_buffer,
                                file_name=filename,
                                mime="application/pdf",
                                use_container_width=True
                            )
                        except Exception as e:
                            st.error(f"Export failed: {str(e)}")
                
                with col2:
                    # Export to DOCX
                    if st.button("📝 DOCX", use_container_width=True):
                        try:
                            doc_name = uploaded_file.name if uploaded_file else "Document"
                            docx_buffer = export_qa_to_docx(
                                st.session_state[SESSION_KEYS["qa_history"]], 
                                doc_name
                            )
                            filename = get_export_filename("docx", doc_name)
                            
                            st.download_button(
                                label="⬇️ Download DOCX",
                                data=docx_buffer,
                                file_name=filename,
                                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                use_container_width=True
                            )
                        except Exception as e:
                            st.error(f"Export failed: {str(e)}")
                
                st.markdown("---")

            st.markdown("**🧹 Performance**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🗑️ Clear Cache", use_container_width=True, help="Clear Streamlit cache to free memory"):
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success("Cache cleared!")
                    st.rerun()
            
            with col2:
                if st.button("🔄 Reset Session", use_container_width=True, help="Clear chat history and reset"):
                    for key in list(st.session_state.keys()):
                        del st.session_state[key]
                    st.success("Session reset!")
                    st.rerun()
            
            # Settings
            
            # Export and Clear buttons
            st.markdown("---")
            
            
            
            # Clear history button
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state[SESSION_KEYS["qa_history"]] = []
                st.rerun()
            
            return uploaded_file
        
        return None

# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    """Main application entry point."""
    
    # Initialize
    initialize_session_state()
    
    # Main header
    st.title("📚 Smart Information Assistant (SIA)")
    st.caption("Supports PDF, Word (DOCX), PowerPoint (PPTX), and Text files")
    
    # Health checks - only show if not already loaded
    if not st.session_state[SESSION_KEYS["doc_loaded"]]:
        # Check Ollama availability
        if not check_ollama_availability():
            st.stop()
    
    # Initialize RAG handler
    rag_handler = RAGHandler()
    
    # Render sidebar
    uploaded_file = render_sidebar()
    
    # Check if document loaded
    if not st.session_state[SESSION_KEYS["doc_loaded"]]:
        st.info("👈 Upload a document file from the sidebar to start asking questions!")
        
        return
    
    # ========================================================================
    # LAYOUT: CHAT LEFT | PDF RIGHT
    # ========================================================================
    col_chat, col_pdf = st.columns([1, 1])
    
    # ------------------------------------------------------------------------
    # LEFT COLUMN: CHAT INTERFACE WITH FULL HISTORY
    # ------------------------------------------------------------------------
    with col_chat:
        st.markdown("### 💬 Chat")

        # Create a container with fixed height for chat messages (scrollable)
        chat_container = st.container(height=700)
        
        with chat_container:
            qa_history = st.session_state[SESSION_KEYS["qa_history"]]

            if qa_history:
                for qa_idx, qa in enumerate(qa_history):
                    with st.chat_message("user"):
                        st.markdown(qa["question"])

                    # Only show assistant message if answer exists
                    if qa["answer"] is not None:
                        with st.chat_message("assistant"):
                            # Show compact mode indicator with confidence
                            mode = qa.get("mode", "rag")
                            confidence = qa.get("confidence_score")
                            
                            if mode == "content_retrieval" and confidence is not None:
                                st.caption(f"📄 Content Retrieval (Confidence: {confidence:.2f})")
                            elif mode == "rag" and confidence is not None:
                                st.caption(f"🤖 AI Synthesis (Confidence: {confidence:.2f})")
                            
                            # Render answer
                            st.markdown(qa["answer"])

                            # Render excerpts if present - IMPROVED DISPLAY
                            # Don't show excerpts for out-of-scope/not relevant answers
                            excerpts = qa.get("excerpts", [])
                            mode = qa.get("mode")
                            
                            if excerpts and mode != "none":
                                st.markdown("**📚 Top Matching Excerpts:**")
                                
                                for ex_i, excerpt in enumerate(excerpts, 1):
                                    page = excerpt.get("page", "Unknown")
                                    text = excerpt.get("text", "")
                                    
                                    # Clean and truncate text
                                    display_text = text.strip()
                                    if len(display_text) > 300:
                                        display_text = display_text[:300].rsplit(" ", 1)[0] + "..."
                                    
                                    # Escape HTML but preserve line breaks
                                    escaped_text = html_lib.escape(display_text)
                                    
                                    # Create clickable excerpt box (no confidence shown)
                                    with st.expander(f"📄 Excerpt {ex_i} - Page {page}", expanded=(ex_i == 1)):
                                        st.markdown(
                                            f'<div style="background-color: #fff9e6; padding: 15px; border-left: 4px solid #ffd700; border-radius: 4px; font-family: inherit; line-height: 1.6;">{escaped_text}</div>',
                                            unsafe_allow_html=True
                                        )
                                        
                                        # Button to jump to page/snippet (icon only)
                                        btn_key = f"goto_{qa_idx}_{ex_i}"
                                        if st.button("🔍", key=btn_key, use_container_width=True):
                                            st.session_state['focus'] = {
                                                'page': page,
                                                'text': text,
                                                'file_type': st.session_state.get('file_type')
                                            }
                                            st.rerun()

                            # Show page references (only for relevant answers)
                            if qa.get("primary_page") and mode != "none":
                                refs_text = f"📍 Primary: Page {qa['primary_page']}"
                                if qa.get("reference_pages"):
                                    refs = ', '.join(map(str, qa['reference_pages']))
                                    refs_text += f" | 📎 Also see: {refs}"
                                st.caption(refs_text)
                    else:
                        # Show processing message if answer is not ready
                        with st.chat_message("assistant"):
                            st.markdown("🔎 Processing your question...")
            else:
                st.info("👋 Ask a question to start chatting with the PDF!")

        # Fixed input box at bottom
        user_query = st.chat_input("Ask a question about the PDF...")
        
        # Process query
        if user_query:
            # Immediately add user question to history
            st.session_state[SESSION_KEYS["qa_history"]].append({
                "question": user_query,
                "answer": None,  # Placeholder for processing
                "primary_page": None,
                "reference_pages": [],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            st.rerun()  # Show question immediately
        
        # Process the last question if it doesn't have an answer yet
        qa_history = st.session_state[SESSION_KEYS["qa_history"]]
        if qa_history and qa_history[-1]["answer"] is None:
            try:
                last_question = qa_history[-1]["question"]
                vectorstore = st.session_state[SESSION_KEYS["vectorstore"]]
                
                # Get confidence threshold from session state or config
                threshold = st.session_state.get('confidence_threshold', CONFIDENCE_THRESHOLD)
                
                # Process using RAG with dynamic threshold
                result = rag_handler.process_query(last_question, vectorstore, threshold=threshold)
                
                # Check if answer indicates out-of-scope (even if relevance check passed)
                answer_text = result.get("answer", "").lower()
                out_of_scope_phrases = [
                    "i apologize, but there is no information",
                    "i apologize, but there are no excerpts",
                    "i apologize, but the provided document does not",
                    "not related to the content",
                    "not directly related to",
                    "does not provide",
                    "does not contain any information about",
                    "does not contain",
                    "no information about",
                    "not relevant to",
                    "outside the scope",
                    "i cannot find",
                    "there is no mention",
                    "the document does not",
                    "the document appears to be about",
                    "the provided document context does not",
                    "since the question is not",
                    "if you have a different question"
                ]
                
                is_out_of_scope = result.get("not_relevant") or any(phrase in answer_text for phrase in out_of_scope_phrases)
                
                if is_out_of_scope:
                    # Update with not relevant response
                    qa_history[-1]["answer"] = result.get("message", result.get("answer", "⚠️ This question is not related to the document content."))
                    qa_history[-1]["excerpts"] = []
                    qa_history[-1]["mode"] = "none"
                    qa_history[-1]["confidence_score"] = None
                    qa_history[-1]["primary_page"] = None
                    qa_history[-1]["reference_pages"] = []
                else:
                    # Check if Content Retrieval mode already returned excerpts
                    if result.get("mode") == "content_retrieval" and result.get("excerpts"):
                        # Content Retrieval: Use pre-built excerpts
                        excerpts = result.get("excerpts", [])
                    else:
                        # RAG mode: Build top-3 excerpts from semantic search results
                        excerpts = []
                        for doc, score in result.get('docs', [])[:3]:
                            excerpts.append({
                                'page': doc.metadata.get('page'),
                                'text': doc.page_content,
                                'score': score
                            })

                    # Update with successful response
                    qa_history[-1]["answer"] = result["answer"]
                    qa_history[-1]["primary_page"] = result.get("primary_page")
                    qa_history[-1]["reference_pages"] = result.get("reference_pages", [])
                    qa_history[-1]["excerpts"] = excerpts
                    qa_history[-1]["mode"] = result.get("mode", "rag")
                    qa_history[-1]["confidence_score"] = result.get("confidence_score")
                
                # Rerun to display answer
                st.rerun()
            
            except Exception as e:
                qa_history[-1]["answer"] = f"❌ Error: {str(e)}"
                st.rerun()
    
    # ------------------------------------------------------------------------
    # RIGHT COLUMN: DOCUMENT PREVIEW
    # ------------------------------------------------------------------------
    with col_pdf:
        st.markdown("### 📖 Document Preview")
        
        # Check if document is available
        if st.session_state.file_path and os.path.exists(st.session_state.file_path):
            file_type = st.session_state.file_type
            
            # PDF Preview
            if file_type == "pdf":
                if PDF_VIEWER_AVAILABLE:
                    try:
                        # Check file size before loading
                        file_size_mb = os.path.getsize(st.session_state.file_path) / (1024 * 1024)

                        if file_size_mb > 50:
                            st.warning(f"⚠️ Large PDF file ({file_size_mb:.1f} MB). Viewer may be slow.")

                        # If a focus snippet is set for PDF, show it above the viewer
                        focus = st.session_state.get('focus')
                        if focus and focus.get('file_type') == 'pdf':
                            snippet = focus.get('text', '')
                            page = focus.get('page')
                            
                            # Clean and truncate snippet for display
                            display_snippet = snippet.strip()
                            if len(display_snippet) > 500:
                                display_snippet = display_snippet[:500] + "..."
                            
                            # Show focused snippet with better styling
                            st.info(f"🎯 **Focused on Page {page}**")
                            st.markdown(
                                f"""
                                <div style="
                                    background: linear-gradient(135deg, #fff9e6 0%, #fffaed 100%);
                                    padding: 20px;
                                    border-left: 5px solid #ffd700;
                                    border-radius: 8px;
                                    margin: 10px 0;
                                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                                ">
                                    <div style="
                                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                                        line-height: 1.8;
                                        color: #333;
                                        font-size: 14px;
                                    ">{html_lib.escape(display_snippet)}</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            
                            # Button to clear focus
                            if st.button("✖️ Clear Focus"):
                                del st.session_state['focus']
                                st.rerun()
                            
                            # Show focused page in PDF viewer
                            st.markdown("---")
                            st.markdown(f"**📄 Page {page}:**")
                            with open(st.session_state.file_path, "rb") as f:
                                pdf_bytes = f.read()
                            pdf_viewer(pdf_bytes, height=700)
                        
                        else:
                            # No focus - show full PDF viewer
                            with open(st.session_state.file_path, "rb") as f:
                                pdf_bytes = f.read()

                            # Display PDF viewer
                            st.markdown("**📄 Full Document:**")
                            try:
                                pdf_viewer(pdf_bytes, height=700)
                            except Exception as viewer_error:
                                st.error(f"PDF Viewer Error: {str(viewer_error)}")
                                st.info("The PDF file exists but the viewer encountered an error. Try refreshing the page.")

                        # Show referenced pages from latest query
                        qa_history = st.session_state[SESSION_KEYS["qa_history"]]
                        if len(qa_history) > 0:
                            latest_qa = qa_history[-1]
                            if latest_qa.get("primary_page"):
                                st.info(f"📍 Latest answer found on page {latest_qa['primary_page']}")
                    
                    except MemoryError:
                        st.error("❌ PDF file too large to display. Consider using a smaller file.")
                    except Exception as e:
                        st.error(f"Error displaying PDF: {str(e)}")
                else:
                    st.warning("⚠️ PDF Viewer not available")
                    st.code("pip install streamlit-pdf-viewer", language="bash")
                    st.info("Install the package above and restart your app to view PDFs")
            
            # Text preview for DOCX, PPTX, TXT
            else:
                if st.session_state.file_content:
                    # Show focus indicator if active
                    focus = st.session_state.get('focus')
                    if focus and focus.get('file_type') != 'pdf':
                        st.info(f"🎯 **Focused on Page {focus.get('page')}** - Scroll down to see highlighted text")
                        if st.button("✖️ Clear Focus"):
                            del st.session_state['focus']
                            st.rerun()
                    
                    st.markdown(f"**File Type:** {file_type.upper()}")
                    
                    # Debug: Show number of pages
                    num_pages = len(st.session_state.file_content)
                    st.caption(f"📄 {num_pages} page(s) loaded")

                    # Build HTML preview with better styling
                    focus_page = None
                    focus_text = None
                    if focus and focus.get('file_type') != 'pdf':
                        focus_page = str(focus.get('page'))
                        focus_text = focus.get('text', '')

                    html_parts = [
                        '''<div id="preview" style="
                            height:700px; 
                            overflow:auto; 
                            padding:12px; 
                            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                            background: #f9f9f9;
                            border-radius: 8px;
                        ">'''
                    ]

                    for page_data in st.session_state.file_content:
                        page_num = page_data.get('page')
                        raw_text = page_data.get('text', '')
                        esc_text = html_lib.escape(raw_text).replace('\n', '<br>')

                        html_parts.append(f'''
                        <div id="page-{page_num}" style="
                            padding: 20px; 
                            margin-bottom: 15px; 
                            border-radius: 8px; 
                            background: white;
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                        ">''')
                        
                        if file_type == 'pptx':
                            html_parts.append(f'<h3 style="color: #2c5aa0; margin-bottom: 15px;">📊 Slide {page_num}</h3>')
                        elif file_type == 'docx':
                            html_parts.append(f'<h3 style="color: #2c5aa0; margin-bottom: 15px;">📄 Page {page_num}</h3>')
                        else:
                            html_parts.append(f'<h3 style="color: #2c5aa0; margin-bottom: 15px;">📝 Content - Page {page_num}</h3>')

                        html_parts.append(f'<div class="page-text" style="line-height: 1.8; color: #333;">{esc_text}</div>')
                        html_parts.append('</div>')

                    # JS to scroll to focus page and highlight a snippet if provided
                    js_snippet = ''
                    if focus_page:
                        safe_snippet = json.dumps(focus_text)
                        js_snippet = f"""
                        <script>
                        window.onload = function() {{{{
                            try {{{{
                                var el = document.getElementById('page-{focus_page}');
                                if (el) {{{{
                                    // Try to find the snippet and wrap it
                                    var snippet = {safe_snippet};
                                    var container = el.querySelector('.page-text');
                                    if (container) {{{{
                                        var html = container.innerHTML;
                                        var s = snippet.replace(/\\n/g, '<br>');
                                        var idx = html.indexOf(s);
                                        if (idx !== -1) {{{{
                                            var before = html.substring(0, idx);
                                            var match = html.substring(idx, idx + s.length);
                                            var after = html.substring(idx + s.length);
                                            container.innerHTML = before + '<mark style="background: linear-gradient(135deg, #fff9e6 0%, #fffaed 100%); padding: 8px; border-radius: 4px; border-left: 4px solid #ffd700;">' + match + '</mark>' + after;
                                        }}}}
                                    }}}}
                                    el.scrollIntoView({{{{behavior: 'smooth', block: 'center'}}}});
                                    el.style.border = '2px solid #ffd700';
                                    el.style.transition = 'border 0.3s ease';
                                }}}}
                            }}}} catch(e) {{{{ console.log(e); }}}}
                        }}}}
                        </script>
                        """

                    html_parts.append(js_snippet)
                    html_parts.append('</div>')

                    full_html = '\n'.join(html_parts)
                    # Render the HTML preview
                    components.html(full_html, height=700, scrolling=True)

                    # Show referenced pages from latest query
                    qa_history = st.session_state[SESSION_KEYS["qa_history"]]
                    if len(qa_history) > 0:
                        latest_qa = qa_history[-1]
                        if latest_qa.get("primary_page"):
                            page_term = "Slide" if file_type == "pptx" else "Page"
                            st.info(f"📍 Latest answer found on {page_term} {latest_qa['primary_page']}")
                else:
                    st.info("No content available for preview")
        else:
            st.info("📄 PDF preview will appear here after upload")

# ============================================================================
# RUN APPLICATION
# ============================================================================
if __name__ == "__main__":
    main()