# Chatbot LLM - Document Q&A RAG System

A Streamlit-based Retrieval Augmented Generation (RAG) chatbot that answers questions about uploaded documents using local LLM inference with Ollama.

## Features

- **Multi-format Document Support**: PDF, DOCX, PPTX, and TXT files
- **Vector-based Retrieval**: ChromaDB for efficient semantic search with SentenceTransformer embeddings
- **Local LLM Inference**: Powered by Ollama (supports llama3, phi, and other models)
- **Page Citations**: Automatic tracking and citation of source pages
- **Interactive UI**: Streamlit interface with chat history and optional PDF viewer
- **Relevance Filtering**: LLM-based guardrail to filter non-relevant queries
- **Persistent Vector Store**: ChromaDB automatically persists embeddings for fast retrieval on subsequent sessions

## System Architecture

```
app.py (Streamlit UI)
├── document/extractors.py (Multi-format text extraction)
├── document/indexer.py (Chunking & embeddings → ChromaDB)
├── retrieval/rag_handler.py (Main RAG orchestrator)
│   ├── Chroma similarity search
│   ├── LLM relevance check
│   ├── Prompt construction
│   └── Response generation
├── utils/ollama_client.py (LLM interface)
├── utils/prompt_manager.py (Prompt templating)
└── utils/page_tracker.py (Citation management)
```

### Data Flow

1. **Document Upload** → Text extraction with page metadata
2. **Chunking** → Split text into overlapping chunks (default: 1200 chars, 150 char overlap)
3. **Embedding** → SentenceTransformer `all-MiniLM-L6-v2` (384 dimensions)
4. **Indexing** → Store in ChromaDB (persists to `./chroma_db`)
5. **Query** → Semantic search + relevance check
6. **Generation** → LLM synthesizes answer with page citations
7. **Display** → Formatted response with primary & reference pages

## Installation

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and on PATH ([Download](https://ollama.ai))
- **GPU recommended** (optional; CPU works but slower)

### Setup Steps

1. Clone or download the repository
   ```bash
   cd Chatbot_LLM
   ```

2. Create a virtual environment (optional but recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Pull the LLM model with Ollama
   ```bash
   ollama pull llama3:8b
   ```
   Other recommended models: `phi4-mini`, `llama3.1:8b`, `neural-chat`

5. (Optional) Create `.env` file for custom configuration
   ```env
   MODEL_NAME=llama3:8b
   TEMPERATURE=0.3
   CHUNK_SIZE=1200
   CHUNK_OVERLAP=150
   ```

## Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501/` with:
- **Left Panel**: Chat history and input
- **Right Panel** (optional): PDF viewer for uploaded documents

## Configuration

Edit `config.py` or set environment variables in `.env`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | `llama3:8b` | Ollama model to use |
| `TEMPERATURE` | `0.3` | LLM creativity (0.0-1.0) |
| `CHUNK_SIZE` | `1200` | Chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Character overlap between chunks |
| `RETRIEVAL_K` | `10` | Top-k chunks to retrieve |
| `PRIMARY_PAGE_THRESHOLD` | `0.15` | Page similarity delta threshold |

## Project Structure

```
Chatbot_LLM/
├── app.py                           # Streamlit UI and orchestration
├── config.py                        # Configuration and constants
├── prompt.txt                       # System prompt template
├── requirements.txt                 # Python dependencies
├── document/
│   ├── extractors.py               # PDF, DOCX, PPTX, TXT loaders
│   ├── indexer.py                  # Chunking and embeddings → Chroma
│   └── __init__.py
├── retrieval/
│   ├── base_retriever.py           # Abstract retriever interface
│   ├── rag_handler.py              # Main RAG orchestrator
│   ├── content_retrieval_handler.py # Alternative retrieval mode
│   └── __init__.py
├── utils/
│   ├── ollama_client.py            # Ollama API wrapper
│   ├── prompt_manager.py           # Prompt building utilities
│   ├── page_tracker.py             # Citation and page selection
│   ├── export_utils.py             # Export/save utilities
│   └── __init__.py
├── models/
│   ├── document.py                 # Data models/schemas
│   └── __init__.py
└── chroma_db/                      # Vector store (persisted)
```

## Key Modules

### `document/extractors.py`
- `extract_text_from_pdf()` - PyPDF2-based PDF parsing
- `extract_text_from_docx()` - python-docx for Word docs
- `extract_text_from_pptx()` - python-pptx for PowerPoint
- `extract_text_from_txt()` - UTF-8 text file reading
- Returns list of `{'text': str, 'page': int}` dicts

### `document/indexer.py`
- `create_chromadb_index()` - Splits text, embeds with SentenceTransformer, stores in ChromaDB
- Metadata includes page numbers for citations

### `retrieval/rag_handler.py`
- `process_query()` - Main entry point
- Retrieves top-k chunks, checks relevance, generates answer
- Returns `{'answer': str, 'primary_page': int, 'reference_pages': list, 'not_relevant': bool}`

### `utils/ollama_client.py`
- `OllamaClient.generate()` - Call LLM for answer generation
- `OllamaClient.check_relevance()` - Relevance guardrail
- Blocking (non-streaming) API calls

### `utils/prompt_manager.py`
- `PromptManager.create_qa_prompt()` - Merges system prompt + context + page tags
- Enforces citation format `[page:X]`

## Usage Examples

### Basic Q&A
1. Upload a PDF/document in the UI
2. Ask a question
3. View the answer with page citations

### Custom Configuration
```python
# In config.py or .env
MODEL_NAME=phi4-mini  # Faster inference
TEMPERATURE=0.1      # More deterministic
CHUNK_SIZE=800       # Smaller chunks
```

### Programmatic Access
```python
from retrieval.rag_handler import RAGHandler
from document.indexer import create_chromadb_index
from langchain_chroma import Chroma

# Create index
vectorstore = create_chromadb_index("path/to/document.pdf")

# Query
handler = RAGHandler(vectorstore)
result = handler.process_query("What is X?")
print(result['answer'])
print(f"See page {result['primary_page']}")
```

## Troubleshooting

### Ollama Connection Issues
- Ensure Ollama is running: `ollama list`
- Check model is pulled: `ollama pull llama3:8b`
- Verify port (default `localhost:11434`)

### Low Answer Quality
- Increase `CHUNK_OVERLAP` to preserve context
- Lower `TEMPERATURE` (0.1-0.2) for factual answers
- Increase `RETRIEVAL_K` to get more context

### Memory Issues
- Use smaller model (e.g., `phi4-mini` instead of `llama3:8b`)
- Reduce `CHUNK_SIZE` to lower embedding memory
- Run on GPU if available

### Chroma Persistence
- Vector store is auto-persisted in `./chroma_db`
- To reset: delete `chroma_db/` folder (will rebuild on next upload)
- Collection name is fixed: `document_qa`

## Requirements

See `requirements.txt` for full dependency list. Key packages:

- **streamlit**: Web UI framework
- **langchain**: RAG orchestration
- **langchain-chroma**: ChromaDB integration
- **sentence-transformers**: Text embeddings
- **chromadb**: Vector database
- **PyPDF2, python-docx, python-pptx**: Document parsing
- **requests**: HTTP client for Ollama API
- **python-dotenv**: Environment variable management

## Performance Notes

- **First upload**: ~10-30 seconds (embedding entire document)
- **Subsequent queries**: ~2-5 seconds (retrieval + generation)
- **Embedding model**: SentenceTransformer `all-MiniLM-L6-v2` (~40MB, 384 dims)
- **LLM inference**: Depends on model size and hardware (GPU recommended)

## Thank You!
