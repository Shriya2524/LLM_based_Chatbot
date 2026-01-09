"""
Configuration settings for the RAG chatbot application.
Centralizes all configuration parameters and environment variables.
"""
import os
from dotenv import load_dotenv

# ============================================================================
# ChromaDB Telemetry Configuration
# ============================================================================
# Disable telemetry completely to avoid version compatibility issues
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["DO_NOT_TRACK"] = "1"

# ============================================================================
# Environment Variables
# ============================================================================
# Load environment variables from .env file (if exists)
load_dotenv()

# ============================================================================
# LLM Model Configuration
# ============================================================================
# Ollama model to use (ensure it's pulled: ollama pull <model_name>)
# Recommended models: llama3:8b, phi4-mini:latest, llama3.1:8b
MODEL_NAME = os.getenv("MODEL_NAME", "llama3:8b")

# Temperature for LLM generation (0.0 = deterministic, 1.0 = creative)
# Lower values (0.1-0.3) recommended for factual Q&A
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

# ============================================================================
# ChromaDB Vector Store Configuration
# ============================================================================
# Directory for persistent vector storage
CHROMA_PERSIST_DIR = "./chroma_db"

# Collection name for document embeddings
COLLECTION_NAME = "document_qa"

# ============================================================================
# Text Chunking Configuration
# ============================================================================
# Chunk size in characters (balance between context and granularity)
# 1200 chars ≈ 200-300 words, tuned for educational PDFs
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1200))

# Overlap between chunks to maintain context continuity
# 150 chars ensures important info isn't split across boundaries
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# ============================================================================
# Embeddings Configuration
# ============================================================================
# SentenceTransformer model for text embeddings
# all-MiniLM-L6-v2: Fast, lightweight, good quality (384 dimensions)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ============================================================================
# Retrieval Configuration
# ============================================================================
# Number of top chunks to retrieve from vector store
RETRIEVAL_K = 10

# Threshold for considering pages as references (distance delta)
# Lower = stricter (only very similar pages), Higher = more references
PRIMARY_PAGE_THRESHOLD = 0.15

# ============================================================================
# Confidence & Mode Selection
# ============================================================================
# Confidence threshold for mode selection (not currently used for filtering)
# Originally for switching between Content Retrieval vs RAG modes
CONFIDENCE_THRESHOLD = 0.8

# ============================================================================
# Prompt Configuration
# ============================================================================
# Path to system prompt template file
PROMPT_TEMPLATE_FILE = "prompt.txt"

# ============================================================================
# Session State Keys
# ============================================================================
# Keys for Streamlit session state management
SESSION_KEYS = {
    "qa_history": "qa_history",          # Chat history
    "vectorstore": "vectorstore",        # ChromaDB instance
    "doc_loaded": "doc_loaded",          # Document loaded flag
    "current_file": "current_file"       # Current filename
}

