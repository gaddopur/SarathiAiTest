"""REST API routes for book management, indexing, health checks, and chat Q&A."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from app.core.factory import check_llm_health
from app.core.models import (
    BookInfo,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ReindexResult,
)
from app.services.chat_agent import LLMUnavailableError

router = APIRouter(prefix="/api", tags=["book-rag"])


def get_container(request: Request):
    """Retrieve the initialized AppContainer from FastAPI app state."""
    return request.app.state.container


@router.get("/health", response_model=HealthResponse)
def health_check(container=Depends(get_container)) -> HealthResponse:
    """Return service health, vector store counts, and LLM reachability."""
    settings = container.settings
    llm_ok, llm_detail = check_llm_health(settings)
    return HealthResponse(
        status="ok",
        books_count=len(container.indexer.discover_pdfs()),
        indexed_chunks=container.vector_store.count(),
        vector_store_backend=container.vector_store.backend_name,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_reachable=llm_ok,
        llm_status_detail=llm_detail,
    )


@router.get("/books", response_model=list[BookInfo])
def list_books(container=Depends(get_container)) -> list[BookInfo]:
    """List PDF books in resources/books and their vector indexing status."""
    return container.indexer.list_books()


@router.post("/books/upload", response_model=BookInfo, status_code=201)
async def upload_book(
    file: Annotated[UploadFile, File(...)],
    container=Depends(get_container),
) -> BookInfo:
    """Upload a PDF into resources/books and index it immediately."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = Path(file.filename).name
    if Path(safe_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    dest_path = container.settings.books_dir / safe_name
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(content)

    try:
        return container.indexer.index_book_file(dest_path)
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}") from exc


@router.post("/books/reindex", response_model=ReindexResult)
def reindex_books(
    force: bool = Query(default=False, description="Force re-indexing of all PDFs."),
    container=Depends(get_container),
) -> ReindexResult:
    """Scan resources/books/ and sync changes with the vector store."""
    return container.indexer.sync_books(force=force)


@router.delete("/books/{book_name}")
def delete_book(book_name: str, container=Depends(get_container)) -> dict:
    """Delete a book PDF from resources/books/ and remove its indexed vectors."""
    deleted = container.indexer.delete_book_file(book_name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Book '{book_name}' not found.")
    return {"deleted": True, "book_name": Path(book_name).name}


@router.post("/chat", response_model=ChatResponse)
def chat_with_books(
    payload: ChatRequest,
    container=Depends(get_container),
) -> ChatResponse:
    """Answer a user question grounded in the indexed PDF books."""
    try:
        return container.agent.ask(payload)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
