"""
ChromaDB indexer for document chunks.
Creates and manages vector store indices with page metadata.

This module handles:
- Text chunking with overlap for context preservation
- Embedding generation using SentenceTransformers
- Vector storage in ChromaDB with persistent storage
- Collection management (create, delete, rebuild)
"""
import os
from typing import List, Dict
import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LangchainDocument
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

# ============================================================================
# ChromaDB Telemetry & Bug Fixes
# ============================================================================
# Disable ChromaDB telemetry to avoid version compatibility issues
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "false"

# Monkey-patch #1: Fix ChromaDB telemetry '_type' attribute error
# Issue: Some ChromaDB versions have a bug in telemetry module
# Fix: Replace telemetry methods with no-op functions
try:
    from chromadb.telemetry.product.posthog import Posthog
    
    def noop_capture(self, *args, **kwargs):
        """No-op replacement for telemetry capture method."""
        pass
    
    Posthog.capture = noop_capture
    
    if hasattr(Posthog, 'send'):
        Posthog.send = noop_capture
        
except Exception:
    pass  # If patching fails, ChromaDB will still work

# Monkey-patch #2: Fix Collection._type attribute error
# Issue: Some operations expect Collection to have a _type property
# Fix: Add _type property if missing
try:
    import chromadb
    from chromadb.api.models.Collection import Collection
    
    if not hasattr(Collection, '_type'):
        Collection._type = property(lambda self: 'Collection')
        
except Exception:
    pass  # If patching fails, ChromaDB will still work


def create_chromadb_index(pages_content: List[Dict[str, any]], 
                          collection_name: str = COLLECTION_NAME):
    """
    Create ChromaDB index with page metadata.
    
    Args:
        pages_content: List of dicts with 'text' and 'page' keys
        collection_name: Name of ChromaDB collection
        
    Returns:
        ChromaDB vectorstore instance
        
    Raises:
        RuntimeError: If ChromaDB initialization fails
        ValueError: If pages_content is empty
    """
    if not pages_content:
        raise ValueError("Cannot create index: pages_content is empty")
    
    # Clean up any existing ChromaDB state
    try:
        # Clear the global ChromaDB client cache
        if hasattr(chromadb, '_client_cache'):
            chromadb._client_cache.clear()
    except:
        pass
    
    # Initialize ChromaDB persistent client with error handling
    try:
        # Ensure persist directory exists
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        
        # Create client with telemetry completely disabled
        settings = Settings(
            anonymized_telemetry=False,
            allow_reset=True,
            is_persistent=True
        )
        client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=settings
        )
    except Exception as e:
        # If client creation fails, try without custom settings
        try:
            client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        except Exception as e2:
            raise RuntimeError(f"Failed to initialize ChromaDB client: {str(e2)}")
    
    # Delete existing collection if it exists
    try:
        # Try to get existing collections
        try:
            existing_collections = client.list_collections()
            collection_names = [col.name for col in existing_collections]
        except (AttributeError, KeyError, TypeError) as e:
            # Handle ChromaDB version incompatibility - try alternative approach
            print(f"Note: Using alternative collection detection method")
            collection_names = []
            try:
                # Try to get the collection directly
                client.get_collection(name=collection_name)
                collection_names = [collection_name]
            except Exception:
                # Collection doesn't exist, which is fine
                pass
        
        if collection_name in collection_names:
            print(f"Deleting existing collection: {collection_name}")
            client.delete_collection(name=collection_name)
    except Exception as e:
        # Not critical - continue with collection creation
        print(f"Note: Skipping collection cleanup: {str(e)}")
    
    # Create documents with metadata
    documents = []
    metadatas = []
    
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
    except Exception as e:
        raise RuntimeError(f"Failed to initialize text splitter: {str(e)}")
    
    # Split documents into chunks
    for page_data in pages_content:
        if not page_data.get("text"):
            continue
        
        try:
            chunks = splitter.split_text(page_data["text"])
            for chunk in chunks:
                if chunk.strip():  # Only add non-empty chunks
                    documents.append(chunk)
                    metadatas.append({"page": page_data["page"]})
        except Exception as e:
            print(f"Warning: Failed to split text from page {page_data.get('page')}: {str(e)}")
            continue
    
    if not documents:
        raise ValueError("No valid text chunks created from document")
    
    # Create embeddings with error handling
    try:
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load embedding model '{EMBEDDING_MODEL}'. "
            f"Error: {str(e)}. "
            f"Please ensure the model is downloaded or check your internet connection."
        )
    
    # Create Langchain documents
    try:
        langchain_docs = [
            LangchainDocument(page_content=doc, metadata=meta)
            for doc, meta in zip(documents, metadatas)
        ]
        print(f"Created {len(langchain_docs)} document chunks")
    except Exception as e:
        raise RuntimeError(f"Failed to create Langchain documents: {str(e)}")
    
    # Create ChromaDB collection
    try:
        print(f"Building ChromaDB index with {len(langchain_docs)} chunks...")
        
        # Use the simplest approach that works with current ChromaDB setup
        # The client we created already has telemetry disabled via Settings
        vectorstore = Chroma.from_documents(
            documents=langchain_docs,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=CHROMA_PERSIST_DIR,
            client=client
        )
        print(f"✓ ChromaDB index created successfully with {len(langchain_docs)} chunks")
            
    except Exception as e:
        # Provide detailed error information
        error_msg = str(e)
        if "'_type'" in error_msg:
            raise RuntimeError(
                f"ChromaDB version incompatibility detected. "
                f"Please run: pip install --upgrade chromadb langchain-chroma"
            )
        else:
            raise RuntimeError(f"Failed to create ChromaDB vectorstore: {error_msg}")
    
    return vectorstore
