# Athenaeum — RAG Chatbot with Evaluation and Multilingual Support

A production-style **Retrieval-Augmented Generation (RAG)** chatbot that answers questions grounded strictly in an indexed book corpus. Features real-time response streaming, persistent conversation memory, multilingual query support, and a two-layer evaluation system using custom metrics and RAGAS.

Built with Cohere multilingual embeddings, Qdrant vector search, Groq LLaMA 3.3 70B, TinyDB conversation memory, a FastAPI backend, and a React frontend — no build step required.

---

## Table of Contents

- [What It Does](#what-it-does)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [How RAG Works Here](#how-rag-works-here)
- [Multilingual Support](#multilingual-support)
- [Evaluation System](#evaluation-system)
- [Setup and Installation](#setup-and-installation)
- [Running the Application](#running-the-application)
- [Docker](#docker)
- [API Reference](#api-reference)
- [Frontend Views](#frontend-views)
- [Configuration Reference](#configuration-reference)
- [Data Pipeline](#data-pipeline)

---

## What It Does

Athenaeum lets you ask natural language questions — in any language — about a curated set of books. Instead of hallucinating answers, the system:

1. Detects the query language with **langdetect**
2. Converts your question into a 1024-dimensional embedding using **Cohere** `embed-multilingual-v3.0`
3. Searches a **Qdrant** vector database for the most semantically similar book passages
4. Feeds the retrieved passages and your conversation history as context to **Groq's LLaMA 3.3 70B**
5. Instructs the model to respond in your detected language
6. Streams the generated answer back to the browser token-by-token via **Server-Sent Events**
7. Evaluates the response quality (context relevance, answer relevance, faithfulness) and saves it alongside the conversation turn in **TinyDB**

Every answer is grounded in the indexed books. The system prompt explicitly instructs the model not to answer beyond the provided source material.

---

## Architecture

```
Browser (React + Babel CDN)
        │
        │  HTTP / SSE
        ▼
FastAPI Server — api.py  (port 8000)
        │
        ├── POST /api/chat/stream ──► detect_language()
        │                                  │
        │                            RAGPipeline.process()
        │                                  │
        │                      ┌───────────┴───────────┐
        │                      │                       │
        │               [Retrieval]             [Generation]
        │               Qdrant DB               Groq LLM
        │              (vectors)           (llama-3.3-70b)
        │                      │                       │
        │               Cohere Embed          Language-aware
        │           (multilingual, 1024-dim)   system prompt
        │                      │
        │               evaluate_response()
        │              (context_relevance,
        │               answer_relevance,
        │               faithfulness)
        │
        ├── GET  /api/conversations ──► TinyDB (conversations.json)
        ├── GET  /api/eval/history  ──► Aggregate eval stats from memory
        ├── POST /api/eval/batch    ──► RAGAS batch evaluation (background)
        ├── GET  /api/eval/status   ──► RAGAS batch result polling
        ├── GET  /api/books         ──► In-memory documents list
        └── GET  /api/system/status ──► Health metrics
```

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Embeddings** | Cohere `embed-multilingual-v3.0` | Convert text → 1024-dim vectors (22 languages) |
| **Vector DB** | Qdrant Cloud | Cosine similarity search over embeddings |
| **LLM** | Groq `llama-3.3-70b-versatile` | Generate answers from retrieved context |
| **Language detection** | `langdetect` | Detect ISO 639-1 language code from query |
| **Memory** | TinyDB (`conversations.json`) | Persist Q&A history and eval metrics locally |
| **Evaluation (per-turn)** | Custom (`src/evaluation.py`) | Context relevance, answer relevance, faithfulness |
| **Evaluation (batch)** | RAGAS + LangChain wrappers | Industry-standard faithfulness + answer relevancy |
| **Backend** | FastAPI + Uvicorn | REST API with SSE streaming |
| **Frontend** | React 18 + Babel CDN | No-build browser UI |
| **Data** | [Kaggle BooksDataset](https://www.kaggle.com/datasets/elvinrustam/books-dataset?resource=download) | Source corpus (90 books after filtering) |
| **Re-ranking** | Cohere `rerank-multilingual-v3.0` | Cross-encoder reranker — improves retrieval precision |
| **Extended data** | Open Library API (`scripts/fetch_books.py`) | Optional 400-600 book dataset across 12 subjects |
| **Testing** | pytest | Unit tests for evaluation, language, generation, and API |

---

## Project Structure

```
Rag chatbot with cohere and tinyDB/
│
├── api.py                  # FastAPI server — all HTTP endpoints, SSE streaming, RAGAS batch eval
├── main.py                 # Interactive CLI chatbot (terminal mode)
├── data.py                 # Loads BooksDataset.csv (or books_extended.csv); filtered in-memory list
├── data_loader.py          # CSV parser with strict null-field filtering
├── check_cols.py           # Utility: inspect CSV column names
├── requirements.txt        # Python dependencies
├── Dockerfile              # Production container (python:3.11-slim)
├── docker-compose.yml      # Local Docker orchestration with .env injection
├── conversations.json      # TinyDB persistent conversation + eval store
├── BooksDataset.csv        # Kaggle book dataset (90 usable entries)
│
├── src/
│   ├── config.py           # API clients, constants, system prompt, validation
│   ├── embedding.py        # Cohere multilingual embedding (documents + queries, batched)
│   ├── generation.py       # Format context + call Groq LLM (language-aware prompt)
│   ├── memory.py           # TinyDB CRUD — save, search, clear, summarise turns
│   ├── rag_pipeline.py     # Orchestrates retrieval → rerank → generation → memory
│   ├── retrieval.py        # Qdrant setup, search, reranking, and live book ingestion
│   ├── language.py         # detect_language() via langdetect; get_language_name()
│   ├── evaluation.py       # Lightweight per-turn metrics: context_relevance, answer_relevance, faithfulness
│   └── rag_evaluator.py    # RAGAS batch evaluation with Groq LLM + Cohere embeddings (LangChain wrappers)
│
├── tests/
│   ├── test_evaluation.py  # 14 tests: cosine math, context relevance, answer relevance, faithfulness
│   ├── test_language.py    #  8 tests: language detection and name mapping
│   ├── test_generation.py  #  9 tests: document formatting and LLM answer generation
│   └── test_api.py         # 11 tests: FastAPI endpoints via TestClient (no real API calls)
│
├── scripts/
│   └── fetch_books.py      # Fetch 400-600 books from Open Library API → books_extended.csv
│
└── rag_frontend/
    ├── Athenaeum RAG Console.html   # Entry point — open this or visit localhost:8000
    ├── app.jsx             # App shell, navigation, top-level state
    ├── chat.jsx            # Chat interface with SSE streaming, LanguageBadge, EvalBadge
    ├── data.jsx            # API utility functions
    ├── history.jsx         # Conversation history browser
    ├── library.jsx         # Book explorer (grid/list)
    ├── status.jsx          # System health dashboard with eval stats card
    ├── icons.jsx           # SVG icon library
    ├── tweaks-panel.jsx    # Draggable settings panel
    ├── styles-core.css     # Design system, typography, layout tokens
    └── styles-views.css    # View-specific styles
```

---

## How RAG Works Here

### Step 1 — Indexing (on server startup)

`data.py` loads `BooksDataset.csv` (or `books_extended.csv` if present) and filters out any row missing a title, author, description, or publish date. The resulting books are embedded using Cohere `embed-multilingual-v3.0` in batches of 96 (trial key limit), and the vectors are upserted into a Qdrant collection named `my_books` with 1024-dimensional cosine-similarity vectors.

### Step 2 — Query (on each user message)

```
User question
    │
    ▼
detect_language(question)           # langdetect → ISO 639-1 code (e.g. "fr", "de")
    │
    ▼
embed_query(question)               # Cohere search_query embedding (multilingual)
    │
    ▼
search_documents(query, k=10)       # Qdrant cosine search — 10 candidates
    │
    ▼
rerank_documents(query, hits, n=3)  # Cohere cross-encoder reranker → top 3
    │
    ▼
format_documents(hits)              # "- Title (Year): Description\n..."
    │
    ▼
get_recent_turns(limit=5)           # Last 5 Q&A pairs from TinyDB
    │
    ▼
generate_answer(question,           # Groq LLaMA 3.3 70B, temp=0.7, max=500 tokens
    retrieved_docs,                 # + language instruction if not English
    conversation_context,
    language)
    │
    ▼
evaluate_response(...)              # context_relevance + answer_relevance + faithfulness
    │
    ▼
memory.save_turn(q, answer,         # Persist Q&A + eval metrics to TinyDB
    eval_metrics)
    │
    ▼
Stream tokens to browser            # SSE: metadata → tokens → eval → complete
```

### Step 3 — Streaming response format (SSE)

The `/api/chat/stream` endpoint sends four event types in order:

```
data: {"type": "metadata", "data": {"question": "...", "sources": [...], "detected_language": "fr"}}

data: {"type": "token", "data": "chunk of answer text"}
data: {"type": "token", "data": "next chunk..."}
...

data: {"type": "eval", "data": {"context_relevance": 0.72, "answer_relevance": 0.85, "faithfulness": "faithful"}}

data: {"type": "complete"}
```

---

## Re-ranking

After the initial Qdrant vector search, results are passed through Cohere's `rerank-multilingual-v3.0` cross-encoder before reaching the LLM.

**Why this improves quality:**
- Vector search (bi-encoder) embeds query and documents independently — it's fast but less precise
- A cross-encoder reads the query and each document *together*, giving a much more accurate relevance score
- Retrieving 10 candidates then reranking to 3 means the LLM always gets the 3 most relevant books, not just the 3 nearest vectors

**Fallback:** if the Cohere Rerank API fails for any reason, the pipeline falls back to the original vector-ranked order (top-3) so the response always completes.

The rerank step is in `src/retrieval.py:rerank_documents` and `search_and_rerank`.

---

## Live Book Ingestion

Books can be added to the index without restarting the server via `POST /api/books/ingest`.

```json
POST /api/books/ingest
{
  "name": "Thinking, Fast and Slow",
  "author": "Daniel Kahneman",
  "year": 2011,
  "description": "A landmark book on the two systems that drive the way we think..."
}
```

The book is immediately embedded and upserted into Qdrant, and appended to the in-memory list so `GET /api/books` reflects it instantly. No server restart needed.

For bulk ingestion of a larger dataset, use `scripts/fetch_books.py` (offline batch pipeline) and restart the server.

---

## Multilingual Support

Athenaeum implements **cross-lingual retrieval with multilingual response generation** — two distinct capabilities that together make the system language-agnostic end to end.

**Cross-lingual retrieval** means a query in French or Arabic correctly retrieves English book descriptions — no translation needed. `embed-multilingual-v3.0` and `rerank-multilingual-v3.0` encode queries and documents into a shared 1024-dimensional semantic space regardless of language, so meaning is preserved across language boundaries.

**Multilingual response generation** means the answer is returned in the same language the user asked in. Without explicit enforcement, LLMs default to English even when the query is in another language. This project adds:

1. **Detection** — `src/language.py` uses `langdetect` to identify the ISO 639-1 language code. Defaults to `"en"` for queries under 10 characters or on detection failure.

2. **Explicit language instruction** — if the detected language is not English, the system prompt receives:
   ```
   IMPORTANT: The user asked in French. Respond in French. Do NOT respond in English.
   ```
   This makes the response language deterministic rather than relying on the LLM to guess.

3. **Frontend** — a `LanguageBadge` component in `chat.jsx` displays the detected language code next to each response.

**Note on the corpus:** the indexed books are primarily English-language titles. The multilingual capability means users can query in their own language and receive answers in that language, with retrieval working correctly across the language boundary. A production system would pair this with a multilingual document corpus.

**Supported languages include:** English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Russian, Chinese, Japanese, Korean, Arabic, Turkish, Swedish, and more.

---

## Evaluation System

Athenaeum has two independent evaluation layers.

### Layer 1 — Lightweight per-turn evaluation (`src/evaluation.py`)

Runs automatically on every streaming response. Three metrics:

| Metric | Method | Returns |
|---|---|---|
| `context_relevance` | Average Qdrant cosine similarity score of retrieved docs | float (0–1) |
| `answer_relevance` | Cosine similarity between question and answer embeddings (Cohere) | float (0–1) |
| `faithfulness` | Groq LLM-as-judge — is the answer grounded in the context? | `"faithful"` / `"partial"` / `"unfaithful"` |

Results are:
- Streamed to the browser as an `eval` SSE event
- Saved alongside the conversation turn in TinyDB
- Aggregated at `GET /api/eval/history`

### Layer 2 — RAGAS batch evaluation (`src/rag_evaluator.py`)

Industry-standard evaluation using the [RAGAS](https://docs.ragas.io) framework. Triggered on demand.

- **Start:** `POST /api/eval/batch` with `{"limit": 10}` — evaluates the last N conversation turns
- **Poll:** `GET /api/eval/status` — returns `"idle"` / `"running"` / `"done"` / `"error"` plus results
- **LLM judge:** Groq `llama-3.3-70b-versatile` via `LangchainLLMWrapper`
- **Embeddings:** Cohere `embed-multilingual-v3.0` via `LangchainEmbeddingsWrapper`
- **Metrics:** RAGAS `faithfulness` + `answer_relevancy`
- **Output:** `avg_faithfulness`, `avg_answer_relevancy`, per-sample scores

Runs in a FastAPI background task (`asyncio.to_thread`) so it does not block the API. Expect 30–120 seconds for 10 turns depending on Groq API latency.

---

## Testing

Run the test suite (no API keys or network access required — all external calls are mocked):

```bash
pytest tests/ -v
```

| File | Tests | What's covered |
|---|---|---|
| `test_evaluation.py` | 14 | Cosine math, context relevance, answer relevance (mock Cohere), faithfulness (mock Groq) |
| `test_language.py` | 8 | Language detection (mock langdetect), name mapping, fallback behaviour |
| `test_generation.py` | 9 | Document formatting edge cases, LLM answer generation (mock Groq), language prompt injection |
| `test_api.py` | 11 | FastAPI endpoints via TestClient — status, books, conversations, ingestion, eval |

---

## Setup and Installation

### Prerequisites

- Python 3.9+
- A [Cohere](https://cohere.com) API key (free tier works)
- A [Groq](https://groq.com) API key (free tier works)
- A [Qdrant Cloud](https://cloud.qdrant.io) cluster URL + API key (free tier works)

### 1. Clone and create virtual environment

```bash
git clone <your-repo>
cd "Rag chatbot with cohere and tinyDB"
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart
```

### 3. Create a `.env` file

```env
COHERE_API_KEY=your_cohere_key_here
GROQ_API_KEY=your_groq_key_here
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_key_here
```

### 4. (Optional) Fetch extended book dataset

```bash
python scripts/fetch_books.py
```

This fetches 400–600 books from the Open Library API (no API key required) and saves them to `books_extended.csv`. The server prefers this file over `BooksDataset.csv` automatically on next startup.

---

## Running the Application

### Web UI (recommended)

```bash
uvicorn api:app --reload
```

Open **`http://localhost:8000`** in your browser. The server serves the React frontend and all static assets automatically.

On first startup the server will:
- Validate all API keys
- Load and filter books from CSV
- Generate Cohere embeddings for all books
- Upsert embeddings into Qdrant
- Begin serving requests

This takes ~10–15 seconds depending on network speed.

### CLI Mode (terminal only)

```bash
python main.py
```

Supports commands: `help`, `memory stats`, `clear memory`, `search <keyword>`, `quit`.

---

## Docker

### Build and run with Docker Compose

```bash
docker compose up --build
```

API keys are read from your local `.env` file. Conversation history is persisted via a volume mount so it survives container restarts.

### Build and run manually

```bash
docker build -t athenaeum .
docker run -p 8000:8000 \
  -e COHERE_API_KEY=... \
  -e GROQ_API_KEY=... \
  -e QDRANT_URL=... \
  -e QDRANT_API_KEY=... \
  athenaeum
```

**Never bake API keys into the image.** Inject them at runtime via environment variables or your cloud provider's secret manager.

---

## API Reference

All endpoints are documented interactively at **`http://localhost:8000/docs`**.

### Chat

#### `POST /api/chat`
Full response (non-streaming).

**Request:** `{"question": "What books discuss leadership?", "search_limit": 3}`

**Response:**
```json
{
  "question": "What books discuss leadership?",
  "answer": "Based on your corpus...",
  "sources": [
    {"title": "High Output Management", "author": "Andrew S. Grove", "year": 1983, "similarity_score": 0.89}
  ]
}
```

#### `POST /api/chat/stream`
SSE streaming. Same request body. Returns the four-event stream described above.

### Memory

#### `GET /api/conversations`
Returns all saved conversation turns. Optional: `?limit=10`.

#### `POST /api/conversations/search`
Search conversation history. `{"keyword": "leadership"}`

#### `DELETE /api/conversations`
Permanently clears all conversation history.

### Evaluation

#### `GET /api/eval/history`
Aggregate per-turn eval stats from recent conversations.

```json
{
  "total_evaluated": 15,
  "avg_context_relevance": 0.72,
  "avg_answer_relevance": 0.84,
  "faithfulness_breakdown": {"faithful": 12, "partial": 2, "unfaithful": 1, "unknown": 0}
}
```

#### `POST /api/eval/batch`
Start RAGAS batch evaluation. `{"limit": 10}` — evaluates last N turns in background.

#### `GET /api/eval/status`
Poll RAGAS evaluation progress and results.

```json
{
  "status": "done",
  "result": {
    "avg_faithfulness": 0.91,
    "avg_answer_relevancy": 0.87,
    "num_samples": 10,
    "scores": [...]
  }
}
```

### Data & System

#### `GET /api/books`
Browse indexed books. Optional: `?limit=20&offset=0`.

#### `GET /api/books/count`
`{"total": 90, "message": "90 books indexed"}`

#### `GET /api/system/status`
```json
{
  "status": "healthy",
  "db_connected": true,
  "books_indexed": 90,
  "vector_db_ready": true,
  "conversations_count": 12,
  "api_version": "1.0.0"
}
```

---

## Frontend Views

The frontend is a single-page React app (Babel transpiled, no bundler) with four views:

| View | Description |
|---|---|
| **Conversation** | Chat with SSE streaming, source cards, `LanguageBadge` (detected language), `EvalBadge` (per-turn metrics) |
| **Library** | Browse all indexed books, search, sort, detail drawer |
| **History** | Browse and search persistent Q&A turns, resume any thread |
| **System** | Live health dashboard (Qdrant, pipeline, uptime) + eval stats card |

**Tweaks panel** (bottom-right corner): accent color (Amber / Emerald / Ink), layout density, status bar toggle.

---

## Configuration Reference

All constants live in `src/config.py`:

| Constant | Value | Description |
|---|---|---|
| `COLLECTION_NAME` | `my_books` | Qdrant collection name |
| `VECTOR_DIMENSION` | `1024` | Embedding output size |
| `SIMILARITY_METRIC` | `cosine` | Vector distance metric |
| `EMBEDDING_MODEL` | `embed-multilingual-v3.0` | Cohere multilingual model |
| `EMBEDDING_BATCH_SIZE` | `96` | Max texts per Cohere API call (trial key limit) |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `LLM_TEMPERATURE` | `0.7` | Generation temperature |
| `LLM_MAX_TOKENS` | `500` | Max tokens per response |
| `RETRIEVAL_LIMIT` | `10` | Qdrant candidates fetched before reranking |
| `SEARCH_LIMIT` | `3` | Final books passed to LLM after reranking |
| `RERANK_MODEL` | `rerank-multilingual-v3.0` | Cohere cross-encoder reranker |
| `MIN_SIMILARITY_SCORE` | `0.1` | Minimum cosine score to include a result |
| `MEMORY_DB_PATH` | `conversations.json` | TinyDB file path |
| `MEMORY_RECENT_LIMIT` | `5` | Conversation turns fed as context to LLM |
| `MEMORY_MAX_TURNS` | `1000` | Max turns before archiving |

---

## Data Pipeline

`data_loader.py` applies strict filtering — any book missing **Title**, **Authors**, **Description**, or **Publish Date** is skipped entirely. This ensures only fully-described books are embedded.

Dataset source: [Books Dataset by Elvin Rustam on Kaggle](https://www.kaggle.com/datasets/elvinrustam/books-dataset?resource=download)

From the original dataset of 204 entries, **90 books pass the filter** (114 skipped due to null fields).

For a larger corpus, run `scripts/fetch_books.py` to fetch 400–600 books from Open Library across 12 subjects (science fiction, biography, history, technology, philosophy, psychology, economics, science, mystery, thriller, fantasy, historical fiction). No API key required.

Each book is stored in Qdrant with this payload:

```json
{
  "name": "Book Title",
  "author": "Author Name",
  "year": 2001,
  "description": "Full book description text..."
}
```

The description field is what gets embedded and searched — Cohere encodes its semantic meaning into a 1024-dimensional multilingual vector, and Qdrant finds the nearest vectors to any query in any supported language.
