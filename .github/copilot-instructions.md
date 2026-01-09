# Copilot instructions for this codebase

## Big picture
- This is a Streamlit RAG chatbot that answers questions about a single uploaded document (PDF/DOCX/PPTX/TXT).
- Flow: user uploads → text is extracted (`document/extractors.py`) → chunks are embedded and indexed in ChromaDB (`document/indexer.py`) → a retriever finds top-k chunks → an LLM (Ollama) synthesizes an answer using a prompt template (`utils/prompt_manager.py`, `prompt.txt`) → UI shows answer and page citations (`app.py`).
- Vector store persists in `./chroma_db`; re-uploading a file clears and rebuilds the collection `document_qa`.

## Key modules and responsibilities
- `app.py`: Streamlit UI, session state, upload handling, left chat/right PDF viewer layout, orchestrates RAG via `RAGHandler`.
- `config.py`: Tunables: model name, chunking, retrieval, thresholds, and session keys. Reads `.env` (optional).
- `document/extractors.py`: Format-specific loaders returning `[{'text', 'page'}]` for pdf/docx/pptx/txt.
- `document/indexer.py`: Splits text (RecursiveCharacterTextSplitter), embeds (SentenceTransformer `all-MiniLM-L6-v2`), builds Chroma collection in `CHROMA_PERSIST_DIR`.
- `retrieval/base_retriever.py`: Contract for retrieval strategies (`process_query`, `format_response`).
- `retrieval/rag_handler.py`: Main retriever. Uses Chroma `similarity_search_with_score`, checks relevance via LLM, builds a context with inline `[Page N]`, generates an answer, and computes primary/reference pages.
- `retrieval/content_retrieval_handler.py`: Alternative mode (not currently wired in UI) that shows raw excerpts with relevance labels.
- `utils/ollama_client.py`: Calls local `ollama run <model>` for generation and relevance checks. No streaming; blocking call.
- `utils/prompt_manager.py` + `prompt.txt`: System instructions and QA/summary prompt builders. Enforces citations like `[page:X]` and structured Markdown sections.
- `utils/page_tracker.py`: Chooses a primary page and additional reference pages based on similarity score deltas (`PRIMARY_PAGE_THRESHOLD`).

## How to run locally
- Requirements: Python 3.10+, a working GPU is optional; ChromaDB stores in `./chroma_db`.
- LLM: Install Ollama and pull the model set in `MODEL_NAME` (default `llama3:8b`). Ensure `ollama` is on PATH.
- Install deps: `pip install -r requirements.txt` (plus `pip install streamlit-pdf-viewer` if you want the right-side preview).
- Start app: `streamlit run app.py`.
- Optional .env: `MODEL_NAME`, `TEMPERATURE`, `CHUNK_SIZE`, `CHUNK_OVERLAP` to tune behavior.

## Data flow per question (contract)
- Input: `question: str`, `vectorstore: Chroma`.
- Retrieval: `vectorstore.similarity_search_with_score(question, k=RETRIEVAL_K)`.
- Guardrail: `OllamaClient.check_relevance(question, context)` returns boolean. If false, return a "not_relevant" result.
- Prompting: `PromptManager.create_qa_prompt(question, context, page_numbers)` merges `prompt.txt` + context with page tags.
- Output: `{ answer, primary_page, reference_pages, not_relevant }` for UI consumption.

## Conventions and patterns
- Always attach page numbers to chunks via `metadata={'page': N}` and propagate them into prompts and UI.
- The collection name is fixed (`document_qa`); `create_chromadb_index` deletes and recreates it on each upload.
- Chunking defaults are tuned for educational PDFs: `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=150` (see `config.py`).
- Relevance thresholding in `page_tracker.py` compares raw similarity scores (lower is better).
- The app records chat history in `SESSION_KEYS['qa_history']` with a placeholder answer, then fills it after generation and `st.rerun()` to keep the UI snappy.

## Extending the system
- New retrieval mode: subclass `BaseRetriever` and implement `process_query` + `format_response`. Wire it in `app.py` (similar to the commented "Content Retrieval" flow).
- New file types: add an extractor in `document/extractors.py` and register it in `extract_text_with_metadata`.
- Different embeddings or vector DB: update `document/indexer.py` (embedding class and `Chroma.from_documents` call). Keep `metadata['page']` intact.
- Prompt changes: edit `prompt.txt` and/or `PromptManager` to adjust structure, tone, or citation format.

## Integration points and gotchas
- Ollama must be installed and the model pulled before running. If `generate` fails, the app will return a generic error; check `ollama run` manually.
- Chroma persistence can be reset by deleting the `chroma_db/` folder. This repo already persists under that path.
- The optional PDF viewer (`streamlit_pdf_viewer`) is not a hard dependency; the app falls back to instructions if missing.
- Windows paths are used in development; keep file encodings UTF-8 when reading text (`errors="ignore"` in TXT extractor).

## Examples to follow
- End-to-end RAG flow: `app.py` → `RAGHandler.process_query` → `PromptManager` → `OllamaClient` → `page_tracker`.
- Minimal retriever interface: see `retrieval/base_retriever.py` and `retrieval/content_retrieval_handler.py` for a simple excerpt-only implementation.
