"""PDF loading, hashing, and chunking using LangChain loaders and splitters."""

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for incremental change detection."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    file_hash: str | None = None,
) -> tuple[list[Document], list[str], int]:
    """Load a PDF file, split into overlapping chunks, and attach citation metadata.

    Returns:
        (chunks, chunk_ids, total_pages)
    """
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    non_empty_pages: list[Document] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not " ".join(text.split()):
            continue
        non_empty_pages.append(
            Document(
                page_content=text,
                metadata={
                    "book_name": pdf_path.name,
                    "source": str(pdf_path),
                    "page": page_idx,
                },
            )
        )

    if not non_empty_pages:
        raise ValueError(
            f"'{pdf_path.name}' contains no extractable text (it may be a scanned image PDF)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(non_empty_pages)

    resolved_hash = file_hash or compute_file_sha256(pdf_path)
    chunk_ids: list[str] = []
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["sha256"] = resolved_hash
        chunk_ids.append(f"{pdf_path.name}::chunk::{idx}")

    return chunks, chunk_ids, total_pages
