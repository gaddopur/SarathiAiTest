"""End-to-end tests for PDF ingestion, incremental indexing, and LangChain RAG chat."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from fpdf import FPDF
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from app.config import Settings
from app.core.factory import (
    create_embeddings,
    create_vector_store,
    register_llm_provider,
    register_vector_store,
)
from app.core.store_adapter import VectorStoreAdapter
from app.main import AppContainer, build_container, create_app
from app.services.book_indexer import BookIndexer
from app.services.chat_agent import BookChatAgent, LLMUnavailableError


class DeterministicKeywordEmbeddings(Embeddings):
    """Lightweight offline embeddings based on keyword buckets for fast deterministic tests."""

    KEYWORDS = [
        "python",
        "fastapi",
        "async",
        "astronomy",
        "jupiter",
        "mars",
        "cooking",
        "pasta",
        "database",
        "chroma",
    ]

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(kw)) for kw in self.KEYWORDS]
        # Ensure non-zero vector for cosine similarity stability.
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0:
            return [1.0] + [0.0] * (len(self.KEYWORDS) - 1)
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeRagChatModel(BaseChatModel):
    """Deterministic LangChain chat model echoing grounded context or simulating failures."""

    should_fail: bool = False
    last_prompt_text: str = ""

    @property
    def _llm_type(self) -> str:
        return "fake-rag-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.should_fail:
            raise ConnectionError("Simulated Ollama offline error")

        combined = "\n".join(str(m.content) for m in messages)
        self.last_prompt_text = combined
        # Extract the first excerpt line for easy assertion in tests.
        first_line = next(
            (line for line in combined.splitlines() if line.startswith("[Excerpt 1")),
            "No excerpt",
        )
        reply = f"Grounded answer based on {first_line}."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def _create_sample_pdf(path: Path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 10, text=page_text)
    pdf.output(str(path))


@pytest.fixture(params=["chroma", "in_memory"])
def test_client_factory(request, tmp_path: Path):
    """Provide a TestClient wired with either Chroma or InMemory vector store."""
    backend = request.param

    def _make_client(should_fail_llm: bool = False):
        books_dir = tmp_path / "resources" / "books"
        data_dir = tmp_path / "data"
        chroma_dir = data_dir / "chroma"
        manifest_path = data_dir / "index_manifest.json"
        books_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        settings = Settings(
            books_dir=books_dir,
            data_dir=data_dir,
            chroma_persist_dir=chroma_dir,
            chroma_collection=f"test_books_{backend}",
            index_manifest_path=manifest_path,
            vector_store_backend=backend,
            chunk_size=300,
            chunk_overlap=50,
            top_k=3,
            auto_index_on_startup=True,
        )
        embeddings = DeterministicKeywordEmbeddings()
        vector_store: VectorStoreAdapter = create_vector_store(settings, embeddings)
        llm = FakeRagChatModel(should_fail=should_fail_llm)
        indexer = BookIndexer(settings=settings, vector_store=vector_store)
        agent = BookChatAgent(settings=settings, vector_store=vector_store, llm=llm)
        container = AppContainer(
            settings=settings,
            embeddings=embeddings,
            vector_store=vector_store,
            llm=llm,
            indexer=indexer,
            agent=agent,
        )
        app = create_app(settings=settings, container=container)
        return app, container, books_dir

    return _make_client


def test_startup_indexing_and_chat_with_citations(test_client_factory):
    app, container, books_dir = test_client_factory()
    _create_sample_pdf(
        books_dir / "python_guide.pdf",
        [
            "Python and FastAPI make building async web APIs clean and fast.",
            "Chroma is an open-source vector database used in local RAG pipelines.",
        ],
    )
    _create_sample_pdf(
        books_dir / "astronomy_101.pdf",
        [
            "Jupiter is the largest planet in our solar system with a Great Red Spot.",
            "Mars is known as the Red Planet due to iron oxide on its surface.",
        ],
    )

    with TestClient(app) as client:
        ui_res = client.get("/")
        assert ui_res.status_code == 200

        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["books_count"] == 2
        assert health_data["indexed_chunks"] >= 2

        books_res = client.get("/api/books")
        assert books_res.status_code == 200
        books = books_res.json()
        assert [b["name"] for b in books] == ["astronomy_101.pdf", "python_guide.pdf"]
        assert all(b["indexed"] and b["page_count"] == 2 for b in books)

        # Query astronomy across all books
        chat_res = client.post(
            "/api/chat",
            json={"question": "Tell me about Jupiter in astronomy."},
        )
        assert chat_res.status_code == 200
        payload = chat_res.json()
        assert "used_fallback" not in payload
        assert "Grounded answer" in payload["answer"]
        assert payload["citations"]
        assert payload["citations"][0]["book_name"] == "astronomy_101.pdf"
        assert payload["citations"][0]["page"] == 1

        # Query restricted to python_guide.pdf
        filtered_res = client.post(
            "/api/chat",
            json={
                "question": "What does the book say about FastAPI and async?",
                "book_filter": "python_guide.pdf",
            },
        )
        assert filtered_res.status_code == 200
        filtered_payload = filtered_res.json()
        assert all(
            c["book_name"] == "python_guide.pdf" for c in filtered_payload["citations"]
        )


def test_incremental_sync_upload_and_delete(test_client_factory, tmp_path: Path):
    app, container, books_dir = test_client_factory()
    _create_sample_pdf(
        books_dir / "cooking.pdf",
        ["Classic Italian pasta requires boiling salted water and al dente timing."],
    )

    with TestClient(app) as client:
        # Second sync with no changes -> unchanged
        reindex_1 = client.post("/api/books/reindex").json()
        assert reindex_1["unchanged"] == ["cooking.pdf"]
        assert reindex_1["added"] == []

        # Upload a second PDF via API
        extra_pdf = tmp_path / "fastapi_notes.pdf"
        _create_sample_pdf(extra_pdf, ["FastAPI uses Pydantic models for validation."])
        with extra_pdf.open("rb") as fh:
            upload_res = client.post(
                "/api/books/upload",
                files={"file": ("fastapi_notes.pdf", fh, "application/pdf")},
            )
        assert upload_res.status_code == 201
        assert upload_res.json()["indexed"] is True

        # Modify cooking.pdf on disk and reindex -> updated
        _create_sample_pdf(
            books_dir / "cooking.pdf",
            [
                "Classic Italian pasta uses semolina flour.",
                "Page two covers homemade tomato sauce.",
            ],
        )
        reindex_2 = client.post("/api/books/reindex").json()
        assert reindex_2["updated"] == ["cooking.pdf"]

        # Delete via API
        del_res = client.delete("/api/books/cooking.pdf")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        remaining = [b["name"] for b in client.get("/api/books").json()]
        assert remaining == ["fastapi_notes.pdf"]


def test_llm_offline_returns_503_without_fallback(test_client_factory):
    app, _container, books_dir = test_client_factory(should_fail_llm=True)
    _create_sample_pdf(
        books_dir / "python_book.pdf",
        ["FastAPI supports dependency injection and async endpoints."],
    )

    with TestClient(app) as client:
        res = client.post("/api/chat", json={"question": "How does FastAPI work?"})
        assert res.status_code == 503
        body = res.json()
        assert "Simulated Ollama offline error" in body["detail"]


def test_startup_fails_when_ollama_is_unreachable(tmp_path: Path, monkeypatch):
    import httpx

    def _raise_connect_error(*_args, **_kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr("app.core.factory.httpx.get", _raise_connect_error)

    settings = Settings(
        books_dir=tmp_path / "books",
        data_dir=tmp_path / "data",
        chroma_persist_dir=tmp_path / "data" / "chroma",
        index_manifest_path=tmp_path / "data" / "index_manifest.json",
        llm_provider="ollama",
        llm_base_url="http://127.0.0.1:11434",
    )

    with pytest.raises(LLMUnavailableError, match="Ollama not reachable"):
        build_container(settings)

    app = create_app(settings=settings)
    with pytest.raises(LLMUnavailableError, match="Ollama not reachable"):
        with TestClient(app):
            pass


def test_factory_rejects_unknown_backend_and_allows_custom_registration(tmp_path: Path):
    settings = Settings(
        books_dir=tmp_path / "books",
        data_dir=tmp_path / "data",
        vector_store_backend="unknown_db",
    )
    with pytest.raises(ValueError, match="Unsupported VECTOR_STORE_BACKEND"):
        create_vector_store(settings, DeterministicKeywordEmbeddings())

    register_vector_store(
        "custom_mem",
        lambda s, e: create_vector_store(
            s.model_copy(update={"vector_store_backend": "in_memory"}), e
        ),
    )
    custom_settings = settings.model_copy(update={"vector_store_backend": "custom_mem"})
    store = create_vector_store(custom_settings, DeterministicKeywordEmbeddings())
    assert store.backend_name == "in_memory"

    register_llm_provider("custom_fake", lambda _s: FakeRagChatModel())
    assert callable(create_embeddings)
