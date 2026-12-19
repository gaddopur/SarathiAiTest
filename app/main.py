"""FastAPI application entrypoint and dependency container."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.core.factory import (
    check_llm_health,
    create_embeddings,
    create_llm,
    create_vector_store,
)
from app.core.store_adapter import VectorStoreAdapter
from app.services.book_indexer import BookIndexer
from app.services.chat_agent import BookChatAgent, LLMUnavailableError

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class AppContainer:
    """Holds instantiated providers and services for the FastAPI application."""

    settings: Settings
    embeddings: Embeddings
    vector_store: VectorStoreAdapter
    llm: BaseChatModel
    indexer: BookIndexer
    agent: BookChatAgent


def build_container(settings: Settings) -> AppContainer:
    """Construct all providers and services from Settings."""
    settings.books_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    llm_ok, llm_detail = check_llm_health(settings)
    if not llm_ok:
        raise LLMUnavailableError(llm_detail)

    embeddings = create_embeddings(settings)
    vector_store = create_vector_store(settings, embeddings)
    llm = create_llm(settings)
    indexer = BookIndexer(settings=settings, vector_store=vector_store)
    agent = BookChatAgent(settings=settings, vector_store=vector_store, llm=llm)

    return AppContainer(
        settings=settings,
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
        indexer=indexer,
        agent=agent,
    )


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_container = container or build_container(resolved_settings)
        fastapi_app.state.container = active_container

        if resolved_settings.auto_index_on_startup:
            sync_result = active_container.indexer.sync_books()
            logger.info(
                "Startup book sync complete: added=%s updated=%s removed=%s unchanged=%s total_chunks=%s",
                sync_result.added,
                sync_result.updated,
                sync_result.removed,
                sync_result.unchanged,
                sync_result.total_chunks,
            )
        yield

    fastapi_app = FastAPI(
        title=resolved_settings.app_title,
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.include_router(api_router)

    if STATIC_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @fastapi_app.get("/", include_in_schema=False)
    def serve_ui():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": f"{resolved_settings.app_title} API is running. Visit /docs."}

    return fastapi_app


app = create_app()
