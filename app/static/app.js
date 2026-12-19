const state = {
  history: [],
  busy: false,
};

const els = {
  llmDot: document.getElementById("llm-dot"),
  llmStatusText: document.getElementById("llm-status-text"),
  backendMeta: document.getElementById("backend-meta"),
  uploadInput: document.getElementById("pdf-upload-input"),
  reindexBtn: document.getElementById("reindex-btn"),
  bookFilter: document.getElementById("book-filter"),
  booksList: document.getElementById("books-list"),
  booksCountBadge: document.getElementById("books-count-badge"),
  activeScopeLabel: document.getElementById("active-scope-label"),
  messages: document.getElementById("messages"),
  chatForm: document.getElementById("chat-form"),
  questionInput: document.getElementById("question-input"),
  sendBtn: document.getElementById("send-btn"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
};

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    els.llmDot.className = `dot ${data.llm_reachable ? "ok" : "warn"}`;
    els.llmStatusText.textContent = data.llm_reachable
      ? `${data.llm_provider}: ${data.llm_model}`
      : `${data.llm_provider} offline (${data.llm_status_detail})`;
    els.backendMeta.textContent =
      `Vector DB: ${data.vector_store_backend} (${data.indexed_chunks} chunks) • ` +
      `Embeddings: ${data.embedding_provider}`;
  } catch (err) {
    els.llmDot.className = "dot warn";
    els.llmStatusText.textContent = "Health check failed";
  }
}

async function fetchBooks() {
  const res = await fetch("/api/books");
  const books = await res.json();
  els.booksCountBadge.textContent = books.length;

  const previousFilter = els.bookFilter.value;
  els.bookFilter.innerHTML = '<option value="">All Indexed Books</option>';
  els.booksList.innerHTML = "";

  if (books.length === 0) {
    const empty = document.createElement("li");
    empty.className = "book-item";
    empty.innerHTML =
      '<div class="book-meta">No PDFs found. Drop PDFs into <code>resources/books/</code> or upload one above.</div>';
    els.booksList.appendChild(empty);
  }

  for (const book of books) {
    const option = document.createElement("option");
    option.value = book.name;
    option.textContent = book.name;
    els.bookFilter.appendChild(option);

    const li = document.createElement("li");
    li.className = "book-item";

    const info = document.createElement("div");
    const title = document.createElement("div");
    title.className = "book-title";
    title.textContent = book.name;

    const meta = document.createElement("div");
    meta.className = "book-meta";
    meta.textContent = book.indexed
      ? `${book.page_count} pages • ${book.chunk_count} chunks • ${formatBytes(book.size_bytes)}`
      : `Not indexed • ${formatBytes(book.size_bytes)}`;

    info.appendChild(title);
    info.appendChild(meta);

    const delBtn = document.createElement("button");
    delBtn.className = "book-delete";
    delBtn.title = `Remove ${book.name}`;
    delBtn.textContent = "✕";
    delBtn.onclick = () => deleteBook(book.name);

    li.appendChild(info);
    li.appendChild(delBtn);
    els.booksList.appendChild(li);
  }

  if ([...els.bookFilter.options].some((o) => o.value === previousFilter)) {
    els.bookFilter.value = previousFilter;
  }
  updateScopeLabel();
}

function updateScopeLabel() {
  const selected = els.bookFilter.value;
  els.activeScopeLabel.textContent = selected
    ? `Searching only inside: ${selected}`
    : "Searching across all indexed books";
}

function appendMessage(role, text, citations = [], isError = false) {
  const welcome = els.messages.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const bubble = document.createElement("div");
  bubble.className = `msg ${role}${isError ? " error" : ""}`;
  bubble.textContent = text;

  if (role === "assistant" && citations.length > 0) {
    const citWrap = document.createElement("div");
    citWrap.className = "citations";

    const citTitle = document.createElement("div");
    citTitle.className = "citations-title";
    citTitle.textContent = `Sources (${citations.length})`;
    citWrap.appendChild(citTitle);

    for (const cit of citations) {
      const item = document.createElement("div");
      item.className = "citation-item";

      const head = document.createElement("div");
      head.className = "citation-head";
      const pageLabel = cit.page != null ? `Page ${cit.page}` : "Page ?";
      const scoreLabel = cit.score != null ? ` • score ${cit.score}` : "";
      head.textContent = `${cit.book_name} (${pageLabel}${scoreLabel})`;

      const snippet = document.createElement("div");
      snippet.className = "citation-snippet";
      snippet.textContent = cit.snippet;

      item.appendChild(head);
      item.appendChild(snippet);
      citWrap.appendChild(item);
    }

    bubble.appendChild(citWrap);
  }

  els.messages.appendChild(bubble);
  els.messages.scrollTop = els.messages.scrollHeight;
  return bubble;
}

async function deleteBook(bookName) {
  if (!confirm(`Delete '${bookName}' and remove its indexed vectors?`)) return;
  await fetch(`/api/books/${encodeURIComponent(bookName)}`, { method: "DELETE" });
  await Promise.all([fetchBooks(), fetchHealth()]);
}

els.uploadInput.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  els.reindexBtn.disabled = true;
  try {
    const res = await fetch("/api/books/upload", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json();
      alert(err.detail || "Upload failed");
    }
    await Promise.all([fetchBooks(), fetchHealth()]);
  } finally {
    els.reindexBtn.disabled = false;
    els.uploadInput.value = "";
  }
});

els.reindexBtn.addEventListener("click", async () => {
  els.reindexBtn.disabled = true;
  els.reindexBtn.textContent = "Indexing...";
  try {
    await fetch("/api/books/reindex", { method: "POST" });
    await Promise.all([fetchBooks(), fetchHealth()]);
  } finally {
    els.reindexBtn.disabled = false;
    els.reindexBtn.textContent = "Re-index";
  }
});

els.bookFilter.addEventListener("change", updateScopeLabel);

els.clearChatBtn.addEventListener("click", () => {
  state.history = [];
  els.messages.innerHTML = "";
});

els.questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.chatForm.requestSubmit();
  }
});

els.chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.busy) return;

  const question = els.questionInput.value.trim();
  if (!question) return;

  state.busy = true;
  els.sendBtn.disabled = true;
  els.questionInput.value = "";

  appendMessage("user", question);
  const thinkingBubble = appendMessage("assistant", "Searching books and thinking...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        book_filter: els.bookFilter.value || null,
        history: state.history,
      }),
    });
    const data = await res.json();
    thinkingBubble.remove();

    if (!res.ok) {
      appendMessage("assistant", data.detail || "Error generating answer.", [], true);
    } else {
      appendMessage("assistant", data.answer, data.citations || [], false);
      state.history.push({ role: "user", content: question });
      state.history.push({ role: "assistant", content: data.answer });
    }
  } catch (err) {
    thinkingBubble.remove();
    appendMessage("assistant", `Request failed: ${err.message}`, [], true);
  } finally {
    state.busy = false;
    els.sendBtn.disabled = false;
    els.questionInput.focus();
  }
});

Promise.all([fetchHealth(), fetchBooks()]);
