# Book AI Chat Agent (`sarathi-book-rag`)

A local **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI** and **LangChain**. Drop or upload PDF books into `resources/books/`, which are split into overlapping text chunks, embedded into a vector store, and queried via a chat interface that grounds every answer in retrieved book excerpts with page citations.

---

## 1. High-Level Design

1. **Pluggable Factory / Registry Pattern (`app/core/factory.py`)**
   - Embeddings, vector stores, and chat LLMs are instantiated through registry dictionaries (`EMBEDDING_REGISTRY`, `VECTOR_STORE_REGISTRY`, `LLM_REGISTRY`) rather than hardcoded in services.
   - Backends can be switched via `.env` or extended in Python with `register_embedding_provider()`, `register_vector_store()`, and `register_llm_provider()`.
2. **Backend-Agnostic Vector Storage (`app/core/store_adapter.py`)**
   - `VectorStoreAdapter` wraps LangChain `VectorStore` differences (such as metadata filtering and delete-by-book) behind a uniform interface (`add_documents`, `delete_book`, `search`, `count`).
3. **Incremental SHA-256 Indexing (`app/services/book_indexer.py`)**
   - A JSON manifest (`data/index_manifest.json`) tracks each indexed book's SHA-256 hash, page count, chunk count, and chunk IDs so unchanged PDFs are skipped on startup/reindex.
4. **Strict LLM Requirement (No Offline Fallback)**
   - The app **requires** the configured LLM backend (default: Ollama) to be reachable:
     - **Startup (`app/main.py`):** `build_container()` calls `check_llm_health(settings)` and raises `LLMUnavailableError` if the LLM backend cannot be reached, causing server startup to fail fast.
     - **Runtime (`app/services/chat_agent.py` & `app/api/routes.py`):** If LLM invocation fails during `/api/chat`, `BookChatAgent.ask()` raises `LLMUnavailableError`, and FastAPI returns HTTP `503 Service Unavailable` rather than returning raw excerpts as a fallback.

---

## 2. Directory Structure

```text
.
├── README.md                       # Setup, architecture, config, and request-flow guide
├── main.py                         # Uvicorn entrypoint (runs app.main:app on 127.0.0.1:8000)
├── pyproject.toml                  # Project metadata, dependencies (Python >=3.11,<3.14), pytest config
├── uv.lock                         # Locked dependency graph
├── .env.example                    # Example environment configuration
├── resources/
│   └── books/                      # Drop-in directory for source .pdf books
├── data/                           # Generated at runtime (not required in git)
│   ├── chroma/                     # Persisted ChromaDB vector database
│   └── index_manifest.json         # Incremental indexing manifest (backend + per-book hashes/chunk IDs)
├── app/
│   ├── __init__.py
│   ├── config.py                   # Pydantic BaseSettings (.env loader & defaults)
│   ├── main.py                     # AppContainer, build_container(), FastAPI create_app() & lifespan
│   ├── core/
│   │   ├── __init__.py
│   │   ├── factory.py              # Registries, builders, and check_llm_health()
│   │   ├── models.py               # Pydantic request/response schemas
│   │   └── store_adapter.py        # VectorStoreAdapter ABC, ChromaVectorStoreAdapter, InMemoryVectorStoreAdapter
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py           # pypdf extraction, SHA-256 hashing, RecursiveCharacterTextSplitter
│   │   ├── book_indexer.py         # Incremental sync between resources/books/ and VectorStoreAdapter
│   │   └── chat_agent.py           # BookChatAgent RAG prompt, LangChain chain, LLMUnavailableError
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py               # FastAPI REST endpoints under /api
│   └── static/
│       ├── index.html              # Single-page chat + book management UI
│       ├── app.js                  # Browser state, fetch calls to /api/*, DOM rendering
│       └── styles.css              # Dark theme styles (including .msg.assistant.error)
└── tests/
    └── test_rag_app.py             # End-to-end tests using FakeRagChatModel & DeterministicKeywordEmbeddings
```

---

## 3. Prerequisites & How to Start

### 3.1 Install Dependencies

The project uses [`uv`](https://docs.astral.sh/uv/) and Python `>=3.11,<3.14`:

```bash
uv sync --all-extras
```

*(Optional)* Create a local `.env` file from the template:

```bash
cp .env.example .env
```

### 3.2 Start Ollama (Required for Default `LLM_PROVIDER=ollama`)

With default settings, the app connects to Ollama at `http://localhost:11434` using model `llama3.2`. If Ollama is not running, the server will refuse to start.

```bash
brew install ollama
ollama serve
# In another terminal:
ollama pull llama3.2
```

Verify Ollama is responding:

```bash
curl http://localhost:11434/api/tags
```

### 3.3 Add PDF Books

Place one or more text-based `.pdf` files into `resources/books/`, or upload them later from the web UI sidebar (`+ Upload PDF`).

> Note: Scanned image-only PDFs without extractable text are rejected by `load_and_chunk_pdf()` with a `ValueError` (HTTP `422` on upload; recorded in `failed` during sync).

### 3.4 Run the Server

```bash
uv run python main.py
```

`main.py` launches Uvicorn (`app.main:app`, `host="127.0.0.1"`, `port=8000`, `reload=True`).

- **Web Chat UI:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 3.5 Run Automated Tests

```bash
uv run pytest -v
```

Tests run **without** Ollama or HuggingFace downloads by injecting `DeterministicKeywordEmbeddings` and `FakeRagChatModel` into `AppContainer` via `create_app(settings=..., container=...)`, except `test_startup_fails_when_ollama_is_unreachable`, which monkeypatches `app.core.factory.httpx.get` to verify startup failure when Ollama is offline.

---

## 4. Configuration Reference (`app/config.py`)

All settings are loaded via `Settings` (`pydantic_settings.BaseSettings`) from environment variables or `.env` (`extra="ignore"`), cached via `get_settings()`.

| Env Variable | Default | Options / Notes |
| --- | --- | --- |
| `APP_TITLE` | `"Book AI Chat Agent"` | FastAPI app title |
| `BOOKS_DIR` | `resources/books` | Directory scanned for `.pdf` files |
| `DATA_DIR` | `data` | Base directory for persisted data |
| `CHROMA_PERSIST_DIR` | `data/chroma` | ChromaDB persistence directory |
| `CHROMA_COLLECTION` | `"books"` | ChromaDB collection name |
| `INDEX_MANIFEST_PATH` | `data/index_manifest.json` | JSON file tracking indexed book hashes & chunk IDs |
| `CHUNK_SIZE` | `800` | Character size per text chunk |
| `CHUNK_OVERLAP` | `150` | Character overlap between adjacent chunks |
| `TOP_K` | `5` | Default number of chunks retrieved per question |
| `EMBEDDING_PROVIDER` | `"huggingface"` | `huggingface`, `sentence_transformers` (alias), `ollama`, `openai` |
| `EMBEDDING_MODEL` | `"sentence-transformers/all-MiniLM-L6-v2"` | Model name for the chosen embedding provider |
| `VECTOR_STORE_BACKEND` | `"chroma"` | `chroma`, `in_memory` |
| `LLM_PROVIDER` | `"ollama"` | `ollama`, `openai` |
| `LLM_MODEL` | `"llama3.2"` | Chat model name |
| `LLM_BASE_URL` | `"http://localhost:11434"` | Base URL for Ollama (or custom OpenAI-compatible server if not starting with `http://localhost:11434`) |
| `LLM_API_KEY` | `""` | API key (required for OpenAI unless using a custom `LLM_BASE_URL`) |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature passed to the chat model |
| `LLM_TIMEOUT_SECONDS` | `60.0` | Timeout passed to `ChatOpenAI` |
| `AUTO_INDEX_ON_STARTUP` | `true` | Automatically run `BookIndexer.sync_books()` during FastAPI lifespan startup |

---

## 5. Providers: Embeddings, Vector Stores, and LLMs (`app/core/factory.py`)

### 5.1 Embedding Providers

1. **`huggingface` / `sentence_transformers` (Default)**
   - Uses `langchain_huggingface.HuggingFaceEmbeddings` with `encode_kwargs={"normalize_embeddings": True}`.
   - Runs locally using `sentence-transformers` (downloads `sentence-transformers/all-MiniLM-L6-v2` on first run).
2. **`ollama`**
   - Uses `langchain_ollama.OllamaEmbeddings(model=settings.embedding_model, base_url=settings.llm_base_url)`.
   - Example `.env`:
     ```dotenv
     EMBEDDING_PROVIDER=ollama
     EMBEDDING_MODEL=nomic-embed-text
     ```
3. **`openai`**
   - Uses `langchain_openai.OpenAIEmbeddings`. Requires installing `langchain-openai` (`uv add langchain-openai`), as it is not included in `pyproject.toml` by default.
   - Passes `api_key=settings.llm_api_key` if set, and `base_url=settings.llm_base_url` if `llm_base_url` is set and does not start with `http://localhost:11434`.

> **Important when changing embeddings:** Different embedding models produce different vector dimensions or spaces. After switching `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL`, force a full re-index (`POST /api/books/reindex?force=true`) or clear `data/chroma` and `data/index_manifest.json`.

### 5.2 Vector Store Backends

1. **`chroma` (Default):** `ChromaVectorStoreAdapter` backed by `langchain_chroma.Chroma` persisted to `CHROMA_PERSIST_DIR`. Supports metadata-filtered search (`{"book_name": book_filter}`) and collection-level metadata deletion (`collection.delete(where={"book_name": book_name})`).
2. **`in_memory`:** `InMemoryVectorStoreAdapter` backed by `langchain_core.vectorstores.InMemoryVectorStore`. Non-persistent; useful for tests or ephemeral runs.

### 5.3 LLM Providers & Health Checks

1. **`ollama` (Default):**
   - Instantiates `langchain_ollama.ChatOllama(model=settings.llm_model, base_url=settings.llm_base_url, temperature=settings.llm_temperature)`.
   - `check_llm_health()` performs `GET {llm_base_url}/api/tags` (2.5s timeout):
     - Returns `(False, ...)` if Ollama is unreachable.
     - Returns `(True, ...)` if Ollama responds (and reports whether `settings.llm_model` is already pulled).
2. **`openai`:**
   - Instantiates `langchain_openai.ChatOpenAI`. Requires `langchain-openai` to be installed.
   - `check_llm_health()` returns `(True, ...)` when `LLM_API_KEY` is set or a non-Ollama `LLM_BASE_URL` is configured; otherwise returns `(False, "LLM_API_KEY is not set for OpenAI provider")`.

---

## 6. Overall Execution & Request Flows

### 6.1 Application Startup Flow (`app/main.py`)

```text
uvicorn app.main:app
  └─▶ create_app() registers /api router, mounts /static, sets lifespan
        └─▶ FastAPI lifespan startup:
              ├─ build_container(settings)
              │    ├─ mkdir books_dir & data_dir
              │    ├─ check_llm_health(settings) ──▶ if False: raise LLMUnavailableError (startup aborts)
              │    ├─ create_embeddings(settings)
              │    ├─ create_vector_store(settings, embeddings)
              │    ├─ create_llm(settings)
              │    ├─ BookIndexer(settings, vector_store)
              │    └─ BookChatAgent(settings, vector_store, llm)
              ├─ Store container on app.state.container
              └─ If AUTO_INDEX_ON_STARTUP=true:
                   └─ container.indexer.sync_books()
                        ├─ Load data/index_manifest.json (reset if backend changed or store empty)
                        ├─ Delete vectors for PDFs removed from resources/books/
                        └─ For each PDF in resources/books/:
                             ├─ Compute SHA-256; skip if unchanged
                             ├─ If modified, delete old vectors for that book
                             └─ load_and_chunk_pdf() -> embed & add_documents() -> save manifest
```

### 6.2 API Endpoints & Flows (`app/api/routes.py`)

All API routes are mounted under `/api` and retrieve the container via `Depends(get_container)` (`request.app.state.container`).

| Method & Path | Handler | Request / Params | Response / Status | Flow Summary |
| --- | --- | --- | --- | --- |
| `GET /` | `serve_ui` | — | HTML (`index.html`) | Serves the built-in single-page chat UI. |
| `GET /api/health` | `health_check` | — | `200 HealthResponse` | Calls `check_llm_health(settings)` live, counts PDFs in `books_dir`, reads `vector_store.count()`, and returns provider/model metadata. |
| `GET /api/books` | `list_books` | — | `200 list[BookInfo]` | Scans `resources/books/*.pdf` and joins with `index_manifest.json` (`indexed`, `chunk_count`, `page_count`, `sha256`). |
| `POST /api/books/upload` | `upload_book` | Multipart `file` (`.pdf`) | `201 BookInfo` (`400`/`422`/`500` on error) | Validates `.pdf` extension and non-empty body, writes to `books_dir/{safe_name}`, runs `indexer.index_book_file()`. Deletes file and returns `422` if PDF has no extractable text. |
| `POST /api/books/reindex` | `reindex_books` | Query `force: bool = false` | `200 ReindexResult` | Calls `indexer.sync_books(force=force)` and returns `added`, `updated`, `removed`, `unchanged`, `failed`, and `total_chunks`. |
| `DELETE /api/books/{book_name}` | `delete_book` | Path `book_name` | `200 dict` (`404` if missing) | Deletes vectors for `Path(book_name).name` from vector store + manifest and unlinks the PDF file. |
| `POST /api/chat` | `chat_with_books` | JSON `ChatRequest` | `200 ChatResponse` (`503` if LLM fails) | Runs the RAG pipeline in `BookChatAgent.ask()` (detailed below). |

### 6.3 Chat Q&A Pipeline (`POST /api/chat` → `BookChatAgent.ask()`)

```text
POST /api/chat { question, book_filter?, history[], top_k? }
  │
  ├─ 1. Check vector_store.count() == 0
  │      └─ Return ChatResponse instructing user to add & re-index books (no LLM call)
  │
  ├─ 2. Retrieve matching passages
  │      └─ vector_store.search(query=question, top_k=request.top_k or settings.top_k, book_filter=...)
  │         (Embeds query using configured Embeddings -> similarity search with score)
  │
  ├─ 3. If no results returned
  │      └─ Return ChatResponse stating no relevant passages were found (no LLM call)
  │
  ├─ 4. Prepare prompt inputs
  │      ├─ _build_citations(results): book_name, page, chunk_index, score, snippet (<= 320 chars)
  │      ├─ _format_context(results): "[Excerpt N | Book: <name> | Page: <page>]\n<text>"
  │      └─ _convert_history(request): last 6 history items -> HumanMessage / AIMessage
  │
  ├─ 5. Invoke LangChain LCEL chain: (self.prompt | self.llm).invoke(...)
  │      ├─ System prompt instructs LLM to answer ONLY from excerpts & cite [book.pdf, p. N]
  │      └─ On any exception: log & raise LLMUnavailableError -> FastAPI returns HTTP 503
  │
  └─ 6. Return 200 ChatResponse { answer, citations, llm_provider, llm_model, vector_store_backend }
```

### 6.4 Browser UI Flow (`app/static/app.js`)

1. On page load, `app.js` calls `fetchHealth()` (`GET /api/health`) and `fetchBooks()` (`GET /api/books`) to populate the sidebar status badge, book list, and search-scope `<select>` dropdown.
2. Submitting the chat form sends `POST /api/chat` with `{ question, book_filter, history: state.history }`.
3. On HTTP `200`, the assistant reply and expandable source citations (`book_name`, `Page N`, `score`, `snippet`) are rendered, and both turns are appended to `state.history`.
4. On non-2xx responses (such as HTTP `503` if Ollama goes down mid-session) or network errors, `appendMessage(..., isError=true)` renders the error detail styled with `.msg.assistant.error` and does **not** add the failed turn to `state.history`.

---

## 7. Common Modifications & Extension Guide

- **Switch LLM Model (e.g., `qwen2.5`, `mistral`):**
  Update `LLM_MODEL` in `.env` and ensure the model is pulled in Ollama (`ollama pull <model>`).
- **Switch to OpenAI or an OpenAI-Compatible API:**
  1. Install `langchain-openai` (`uv add langchain-openai`).
  2. Set `LLM_PROVIDER=openai`, `LLM_MODEL=...`, `LLM_API_KEY=...` (and `LLM_BASE_URL=...` if using a custom endpoint) in `.env`.
- **Add a Custom LLM, Embedding, or Vector Store Backend:**
  1. Implement a builder function in `app/core/factory.py` (or a new `VectorStoreAdapter` subclass in `app/core/store_adapter.py`).
  2. Register it in `LLM_REGISTRY` / `EMBEDDING_REGISTRY` / `VECTOR_STORE_REGISTRY` or via `register_*()`.
  3. Update `check_llm_health()` in `app/core/factory.py` if the new LLM provider needs a custom reachability check.
- **Adjust Chunking / Retrieval Tuning:**
  Modify `CHUNK_SIZE`, `CHUNK_OVERLAP`, or `TOP_K` in `.env`, then run `POST /api/books/reindex?force=true` (or click **Re-index** after clearing old vectors) if chunk sizes changed.
