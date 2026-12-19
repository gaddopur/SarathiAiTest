"""Pluggable VectorStore adapter over LangChain VectorStore implementations.

LangChain's VectorStore base class standardizes `add_documents` and `similarity_search`,
but metadata filtering and delete-by-metadata vary slightly across backends (Chroma vs.
InMemory vs. Qdrant/FAISS). Wrapping those differences here keeps the rest of the app
completely backend-agnostic.
"""

from abc import ABC, abstractmethod
from typing import Iterable

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore


class VectorStoreAdapter(ABC):
    """Unified vector storage contract used by the book indexer and RAG agent."""

    backend_name: str = "base"

    @property
    @abstractmethod
    def store(self) -> VectorStore:
        """Return the underlying LangChain VectorStore instance."""

    @abstractmethod
    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> None:
        """Insert or update chunk documents in the vector store."""

    @abstractmethod
    def delete_book(self, book_name: str, known_ids: Iterable[str] | None = None) -> None:
        """Delete all chunks belonging to a given book."""

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
        book_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top_k matching documents with similarity/distance scores."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks in the store."""


class ChromaVectorStoreAdapter(VectorStoreAdapter):
    """ChromaDB-backed LangChain VectorStore adapter."""

    backend_name = "chroma"

    def __init__(self, chroma_store: VectorStore) -> None:
        self._store = chroma_store

    @property
    def store(self) -> VectorStore:
        return self._store

    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> None:
        if not documents:
            return
        self._store.add_documents(documents=documents, ids=ids)

    def delete_book(self, book_name: str, known_ids: Iterable[str] | None = None) -> None:
        # Chroma supports metadata-based deletion directly via the underlying collection.
        collection = getattr(self._store, "_collection", None)
        if collection is not None:
            collection.delete(where={"book_name": book_name})
            return
        if known_ids:
            id_list = list(known_ids)
            if id_list:
                self._store.delete(ids=id_list)

    def search(
        self,
        query: str,
        top_k: int = 5,
        book_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        total = self.count()
        if total == 0:
            return []
        effective_k = min(top_k, total)
        filter_dict = {"book_name": book_filter} if book_filter else None
        return self._store.similarity_search_with_score(
            query=query,
            k=effective_k,
            filter=filter_dict,
        )

    def count(self) -> int:
        collection = getattr(self._store, "_collection", None)
        if collection is not None:
            return int(collection.count())
        return 0


class InMemoryVectorStoreAdapter(VectorStoreAdapter):
    """LangChain InMemoryVectorStore adapter (useful for tests or zero-disk runs)."""

    backend_name = "in_memory"

    def __init__(self, memory_store: InMemoryVectorStore) -> None:
        self._store = memory_store

    @property
    def store(self) -> VectorStore:
        return self._store

    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> None:
        if not documents:
            return
        self._store.add_documents(documents=documents, ids=ids)

    def delete_book(self, book_name: str, known_ids: Iterable[str] | None = None) -> None:
        matching_ids = [
            doc_id
            for doc_id, record in self._store.store.items()
            if record.get("metadata", {}).get("book_name") == book_name
        ]
        if known_ids:
            matching_ids = list(set(matching_ids) | set(known_ids))
        if matching_ids:
            self._store.delete(ids=matching_ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
        book_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        if self.count() == 0:
            return []
        filter_fn = (
            (lambda doc: doc.metadata.get("book_name") == book_filter)
            if book_filter
            else None
        )
        return self._store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=filter_fn,
        )

    def count(self) -> int:
        return len(self._store.store)
