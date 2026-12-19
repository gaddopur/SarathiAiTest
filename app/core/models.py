"""Pydantic schemas for API requests, responses, and domain objects."""

from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single turn in conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """Request payload for asking a question against indexed books."""

    question: str = Field(..., min_length=1, max_length=4000)
    book_filter: str | None = Field(
        default=None,
        description="Optional book filename (e.g., 'clean_code.pdf') to restrict search.",
    )
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceCitation(BaseModel):
    """A passage from a book used to ground the AI answer."""

    book_name: str
    page: int | None = None
    chunk_index: int | None = None
    score: float | None = None
    snippet: str


class ChatResponse(BaseModel):
    """Response payload containing the grounded answer and citations."""

    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    llm_provider: str
    llm_model: str
    vector_store_backend: str


class BookInfo(BaseModel):
    """Metadata and indexing status for a PDF book in resources/books."""

    name: str
    size_bytes: int
    indexed: bool
    chunk_count: int = 0
    page_count: int = 0
    sha256: str | None = None


class ReindexResult(BaseModel):
    """Summary of an incremental book indexing sync."""

    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)
    total_chunks: int = 0


class HealthResponse(BaseModel):
    """Service readiness and backend status."""

    status: str
    books_count: int
    indexed_chunks: int
    vector_store_backend: str
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    llm_reachable: bool
    llm_status_detail: str
