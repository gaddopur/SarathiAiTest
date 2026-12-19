"""LangChain RAG chat agent for answering questions strictly from indexed PDF books."""

import logging

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.config import Settings
from app.core.models import ChatRequest, ChatResponse, SourceCitation
from app.core.store_adapter import VectorStoreAdapter

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM backend cannot be reached or fails to respond."""


SYSTEM_PROMPT = """You are a helpful, accurate AI book assistant.
Answer the user's question ONLY using the provided book excerpts below.
Rules:
1. Ground every claim in the provided excerpts and cite the book filename and page number (e.g., [book.pdf, p. 12]).
2. If the excerpts do not contain enough information to answer the question, clearly state that the indexed books do not cover that information—do not guess or invent facts.
3. Keep the answer clear, well-structured, and concise.

Book Excerpts:
{context}
"""


class BookChatAgent:
    """Retrieves relevant book chunks and generates grounded answers via LangChain."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreAdapter,
        llm: BaseChatModel,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{question}"),
            ]
        )

    @staticmethod
    def _build_citations(results: list[tuple[Document, float]]) -> list[SourceCitation]:
        citations: list[SourceCitation] = []
        for doc, score in results:
            snippet = " ".join(doc.page_content.split())
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            citations.append(
                SourceCitation(
                    book_name=str(doc.metadata.get("book_name", "unknown.pdf")),
                    page=doc.metadata.get("page"),
                    chunk_index=doc.metadata.get("chunk_index"),
                    score=round(float(score), 4) if score is not None else None,
                    snippet=snippet,
                )
            )
        return citations

    @staticmethod
    def _format_context(results: list[tuple[Document, float]]) -> str:
        blocks: list[str] = []
        for idx, (doc, _score) in enumerate(results, start=1):
            book_name = doc.metadata.get("book_name", "unknown.pdf")
            page = doc.metadata.get("page", "?")
            blocks.append(
                f"[Excerpt {idx} | Book: {book_name} | Page: {page}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _convert_history(request: ChatRequest) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        for msg in request.history[-6:]:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))
        return messages

    def ask(self, request: ChatRequest) -> ChatResponse:
        """Retrieve matching book passages and generate an answer."""
        if self.vector_store.count() == 0:
            return ChatResponse(
                answer=(
                    "No books are currently indexed. Drop PDF files into "
                    f"'{self.settings.books_dir}' (or upload them in the sidebar) "
                    "and click Re-index."
                ),
                citations=[],
                llm_provider=self.settings.llm_provider,
                llm_model=self.settings.llm_model,
                vector_store_backend=self.vector_store.backend_name,
            )

        top_k = request.top_k or self.settings.top_k
        results = self.vector_store.search(
            query=request.question,
            top_k=top_k,
            book_filter=request.book_filter or None,
        )

        if not results:
            scope = (
                f"in '{request.book_filter}'"
                if request.book_filter
                else "across your indexed books"
            )
            return ChatResponse(
                answer=f"I couldn't find any relevant passages {scope} for that question.",
                citations=[],
                llm_provider=self.settings.llm_provider,
                llm_model=self.settings.llm_model,
                vector_store_backend=self.vector_store.backend_name,
            )

        citations = self._build_citations(results)
        context = self._format_context(results)
        history = self._convert_history(request)

        try:
            chain = self.prompt | self.llm
            ai_msg = chain.invoke(
                {
                    "context": context,
                    "history": history,
                    "question": request.question,
                }
            )
        except Exception as exc:
            logger.exception("LLM invocation failed")
            raise LLMUnavailableError(
                f"LLM provider '{self.settings.llm_provider}' (model '{self.settings.llm_model}') "
                f"failed: {exc}"
            ) from exc

        answer_text = (
            ai_msg.content
            if isinstance(ai_msg.content, str)
            else str(ai_msg.content)
        ).strip()
        return ChatResponse(
            answer=answer_text,
            citations=citations,
            llm_provider=self.settings.llm_provider,
            llm_model=self.settings.llm_model,
            vector_store_backend=self.vector_store.backend_name,
        )
