"""Provider registries and factories for Embeddings, VectorStores, and LLMs.

To add a new model or vector store backend (e.g., Qdrant, FAISS, OpenAI, Gemini),
implement a builder function and register it via the `register_*` helpers or dictionaries.
"""

from collections.abc import Callable
from typing import Any

import httpx
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings
from app.core.store_adapter import (
    ChromaVectorStoreAdapter,
    InMemoryVectorStoreAdapter,
    VectorStoreAdapter,
)

EmbeddingBuilder = Callable[[Settings], Embeddings]
VectorStoreBuilder = Callable[[Settings, Embeddings], VectorStoreAdapter]
LLMBuilder = Callable[[Settings], BaseChatModel]


def _build_huggingface_embeddings(settings: Settings) -> Embeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def _build_ollama_embeddings(settings: Settings) -> Embeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.llm_base_url,
    )


def _build_openai_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "EMBEDDING_PROVIDER='openai' requires `langchain-openai` to be installed."
        ) from exc

    kwargs: dict[str, Any] = {"model": settings.embedding_model}
    if settings.llm_api_key:
        kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url and not settings.llm_base_url.startswith("http://localhost:11434"):
        kwargs["base_url"] = settings.llm_base_url
    return OpenAIEmbeddings(**kwargs)


def _build_chroma_store(settings: Settings, embeddings: Embeddings) -> VectorStoreAdapter:
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    chroma = Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_persist_dir),
    )
    return ChromaVectorStoreAdapter(chroma)


def _build_memory_store(_settings: Settings, embeddings: Embeddings) -> VectorStoreAdapter:
    return InMemoryVectorStoreAdapter(InMemoryVectorStore(embedding=embeddings))


def _build_ollama_llm(settings: Settings) -> BaseChatModel:
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
    )


def _build_openai_llm(settings: Settings) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "LLM_PROVIDER='openai' requires `langchain-openai` to be installed."
        ) from exc

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_seconds,
    }
    if settings.llm_api_key:
        kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url and not settings.llm_base_url.startswith("http://localhost:11434"):
        kwargs["base_url"] = settings.llm_base_url
    return ChatOpenAI(**kwargs)


EMBEDDING_REGISTRY: dict[str, EmbeddingBuilder] = {
    "huggingface": _build_huggingface_embeddings,
    "sentence_transformers": _build_huggingface_embeddings,
    "ollama": _build_ollama_embeddings,
    "openai": _build_openai_embeddings,
}

VECTOR_STORE_REGISTRY: dict[str, VectorStoreBuilder] = {
    "chroma": _build_chroma_store,
    "in_memory": _build_memory_store,
}

LLM_REGISTRY: dict[str, LLMBuilder] = {
    "ollama": _build_ollama_llm,
    "openai": _build_openai_llm,
}


def register_embedding_provider(name: str, builder: EmbeddingBuilder) -> None:
    """Register a custom LangChain Embeddings builder."""
    EMBEDDING_REGISTRY[name.lower()] = builder


def register_vector_store(name: str, builder: VectorStoreBuilder) -> None:
    """Register a custom VectorStoreAdapter builder."""
    VECTOR_STORE_REGISTRY[name.lower()] = builder


def register_llm_provider(name: str, builder: LLMBuilder) -> None:
    """Register a custom LangChain BaseChatModel builder."""
    LLM_REGISTRY[name.lower()] = builder


def create_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured LangChain Embeddings model."""
    key = settings.embedding_provider.lower()
    if key not in EMBEDDING_REGISTRY:
        available = ", ".join(sorted(EMBEDDING_REGISTRY))
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER '{settings.embedding_provider}'. Available: {available}"
        )
    return EMBEDDING_REGISTRY[key](settings)


def create_vector_store(settings: Settings, embeddings: Embeddings) -> VectorStoreAdapter:
    """Instantiate the configured VectorStoreAdapter backend."""
    key = settings.vector_store_backend.lower()
    if key not in VECTOR_STORE_REGISTRY:
        available = ", ".join(sorted(VECTOR_STORE_REGISTRY))
        raise ValueError(
            f"Unsupported VECTOR_STORE_BACKEND '{settings.vector_store_backend}'. Available: {available}"
        )
    return VECTOR_STORE_REGISTRY[key](settings, embeddings)


def create_llm(settings: Settings) -> BaseChatModel:
    """Instantiate the configured LangChain BaseChatModel."""
    key = settings.llm_provider.lower()
    if key not in LLM_REGISTRY:
        available = ", ".join(sorted(LLM_REGISTRY))
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Available: {available}"
        )
    return LLM_REGISTRY[key](settings)


def check_llm_health(settings: Settings) -> tuple[bool, str]:
    """Check whether the configured LLM backend is reachable."""
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        url = f"{settings.llm_base_url.rstrip('/')}/api/tags"
        try:
            resp = httpx.get(url, timeout=2.5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_model = any(
                m == settings.llm_model or m.startswith(f"{settings.llm_model}:")
                for m in models
            )
            if has_model:
                return True, f"Ollama running with model '{settings.llm_model}'"
            return (
                True,
                f"Ollama reachable, but model '{settings.llm_model}' not pulled yet "
                f"(run: ollama pull {settings.llm_model})",
            )
        except Exception as exc:
            return False, f"Ollama not reachable at {settings.llm_base_url} ({exc})"

    if provider == "openai":
        if settings.llm_api_key or not settings.llm_base_url.startswith("http://localhost:11434"):
            return True, f"Configured OpenAI-compatible model '{settings.llm_model}'"
        return False, "LLM_API_KEY is not set for OpenAI provider"

    return True, f"Custom LLM provider '{settings.llm_provider}' configured"
