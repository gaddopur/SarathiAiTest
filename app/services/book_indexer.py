"""Incremental book indexer syncing resources/books/ with the configured VectorStore."""

import json
import logging
from pathlib import Path

from app.config import Settings
from app.core.models import BookInfo, ReindexResult
from app.core.store_adapter import VectorStoreAdapter
from app.services.pdf_loader import compute_file_sha256, load_and_chunk_pdf

logger = logging.getLogger(__name__)


class BookIndexer:
    """Manages discovery and incremental vector indexing of PDF books."""

    def __init__(self, settings: Settings, vector_store: VectorStoreAdapter) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.settings.books_dir.mkdir(parents=True, exist_ok=True)
        self.settings.index_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict:
        path = self.settings.index_manifest_path
        if not path.exists():
            return {"backend": self.vector_store.backend_name, "books": {}}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {"backend": self.vector_store.backend_name, "books": {}}

        # If backend switched (e.g., chroma -> qdrant) or store is empty, re-index cleanly.
        if data.get("backend") != self.vector_store.backend_name or self.vector_store.count() == 0:
            return {"backend": self.vector_store.backend_name, "books": {}}
        return data

    def _save_manifest(self, manifest: dict) -> None:
        manifest["backend"] = self.vector_store.backend_name
        self.settings.index_manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    def discover_pdfs(self) -> list[Path]:
        """Return sorted list of PDF files currently in books_dir."""
        self.settings.books_dir.mkdir(parents=True, exist_ok=True)
        return sorted(
            p for p in self.settings.books_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
        )

    def sync_books(self, force: bool = False) -> ReindexResult:
        """Incrementally sync PDFs in books_dir with the vector store."""
        manifest = (
            {"backend": self.vector_store.backend_name, "books": {}}
            if force
            else self._load_manifest()
        )
        indexed_books: dict[str, dict] = manifest.setdefault("books", {})
        current_pdfs = {p.name: p for p in self.discover_pdfs()}

        result = ReindexResult()

        # 1. Remove books deleted from resources/books
        for book_name in list(indexed_books.keys()):
            if book_name not in current_pdfs or force:
                known_ids = indexed_books[book_name].get("chunk_ids", [])
                self.vector_store.delete_book(book_name, known_ids=known_ids)
                del indexed_books[book_name]
                if book_name not in current_pdfs:
                    result.removed.append(book_name)

        # 2. Add or update current PDFs
        for book_name, pdf_path in current_pdfs.items():
            file_hash = compute_file_sha256(pdf_path)
            existing = indexed_books.get(book_name)

            if existing and existing.get("sha256") == file_hash:
                result.unchanged.append(book_name)
                continue

            is_update = existing is not None
            if is_update:
                self.vector_store.delete_book(
                    book_name,
                    known_ids=existing.get("chunk_ids", []),
                )

            try:
                chunks, chunk_ids, total_pages = load_and_chunk_pdf(
                    pdf_path=pdf_path,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                    file_hash=file_hash,
                )
                self.vector_store.add_documents(chunks, ids=chunk_ids)
                indexed_books[book_name] = {
                    "sha256": file_hash,
                    "chunk_count": len(chunks),
                    "page_count": total_pages,
                    "chunk_ids": chunk_ids,
                }
                if is_update:
                    result.updated.append(book_name)
                else:
                    result.added.append(book_name)
            except Exception as exc:
                logger.exception("Failed to index book %s", book_name)
                result.failed[book_name] = str(exc)

        self._save_manifest(manifest)
        result.total_chunks = self.vector_store.count()
        return result

    def index_book_file(self, pdf_path: Path) -> BookInfo:
        """Index or re-index a single PDF file already saved in books_dir."""
        manifest = self._load_manifest()
        indexed_books: dict[str, dict] = manifest.setdefault("books", {})
        book_name = pdf_path.name

        if book_name in indexed_books:
            self.vector_store.delete_book(
                book_name,
                known_ids=indexed_books[book_name].get("chunk_ids", []),
            )

        file_hash = compute_file_sha256(pdf_path)
        chunks, chunk_ids, total_pages = load_and_chunk_pdf(
            pdf_path=pdf_path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            file_hash=file_hash,
        )
        self.vector_store.add_documents(chunks, ids=chunk_ids)
        indexed_books[book_name] = {
            "sha256": file_hash,
            "chunk_count": len(chunks),
            "page_count": total_pages,
            "chunk_ids": chunk_ids,
        }
        self._save_manifest(manifest)

        return BookInfo(
            name=book_name,
            size_bytes=pdf_path.stat().st_size,
            indexed=True,
            chunk_count=len(chunks),
            page_count=total_pages,
            sha256=file_hash,
        )

    def delete_book_file(self, book_name: str) -> bool:
        """Delete a PDF from books_dir and remove its vectors."""
        safe_name = Path(book_name).name
        pdf_path = self.settings.books_dir / safe_name
        manifest = self._load_manifest()
        indexed_books: dict[str, dict] = manifest.setdefault("books", {})

        existed = pdf_path.exists() or safe_name in indexed_books
        if safe_name in indexed_books:
            self.vector_store.delete_book(
                safe_name,
                known_ids=indexed_books[safe_name].get("chunk_ids", []),
            )
            del indexed_books[safe_name]
            self._save_manifest(manifest)

        if pdf_path.exists():
            pdf_path.unlink()

        return existed

    def list_books(self) -> list[BookInfo]:
        """List all PDFs in books_dir alongside their indexing status."""
        manifest = self._load_manifest()
        indexed_books: dict[str, dict] = manifest.get("books", {})
        books: list[BookInfo] = []
        for pdf_path in self.discover_pdfs():
            entry = indexed_books.get(pdf_path.name)
            books.append(
                BookInfo(
                    name=pdf_path.name,
                    size_bytes=pdf_path.stat().st_size,
                    indexed=entry is not None,
                    chunk_count=entry.get("chunk_count", 0) if entry else 0,
                    page_count=entry.get("page_count", 0) if entry else 0,
                    sha256=entry.get("sha256") if entry else None,
                )
            )
        return books
