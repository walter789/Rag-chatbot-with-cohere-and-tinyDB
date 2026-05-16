# Athenaeum — RAG Chatbot with Cohere and TinyDB

A production-grade **Retrieval-Augmented Generation (RAG)** chatbot that answers questions grounded strictly in an indexed book corpus. Built with Cohere embeddings, Qdrant vector search, Groq LLM, TinyDB conversation memory, a FastAPI backend, and a React frontend — no build step required.

---

## Table of Contents

- [What It Does](#what-it-does)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [How RAG Works Here](#how-rag-works-here)
- [CORS Configuration](#cors-configuration)
- [Setup and Installation](#setup-and-installation)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Frontend Views](#frontend-views)
- [Configuration Reference](#configuration-reference)
- [Data Pipeline](#data-pipeline)

---

## What It Does

Athenaeum lets you ask natural language questions about a curated set of books. Instead of hallucinating answers, the system:

1. Converts your question into a 1024-dimensional embedding using **Cohere**
2. Searches a **Qdrant** vector database for the most semantically similar book passages
3. Feeds the retrieved passages + your conversation history as context to **Groq's LLaMA 3.3 70B**
4. Streams the generated answer back to the browser token-by-token via **Server-Sent Events**
5. Saves every Q&A turn to **TinyDB** for persistent memory and future context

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
        ├── POST /api/chat/stream ──► RAGPipeline.process()
        │                                  │
        │                           ┌──────┴──────┐
        │                           │             │
        │                    [Retrieval]    [Generation]
        │                     Qdrant DB      Groq LLM
        │                    (vectors)    (llama-3.3-70b)
        │                           │             │
        │                    Cohere Embed   Conversation
        │                    (1024-dim)     Context
        │
        ├── GET  /api/conversations ──► TinyDB (conversations.json)
        ├── GET  /api/books         ──► In-memory documents list
        └── GET  /api/system/status ──► Health metrics
```

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Embeddings** | Cohere `embed-english-v3.0` | Convert text → 1024-dim vectors |
| **Vector DB** | Qdrant Cloud | Cosine similarity search over embeddings |
| **LLM** | Groq `llama-3.3-70b-versatile` | Generate answers from retrieved context |
| **Memory** | TinyDB (`conversations.json`) | Persist Q&A history locally |
| **Backend** | FastAPI + Uvicorn | REST API with SSE streaming |
| **Frontend** | React 18 + Babel CDN | No-build browser UI |
| **Data** | Kaggle BooksDataset.csv | Source corpus (90 books after filtering) |

---

## Project Structure

```
Rag chatbot with cohere and tinyDB/
│
├── api.py                  # FastAPI server — all HTTP endpoints, SSE streaming
├── main.py                 # Interactive CLI chatbot (terminal mode)
├── data.py                 # Loads BooksDataset.csv; falls back to sample books
├── data_loader.py          # CSV parser with strict null-field filtering
├── check_cols.py           # Utility: inspect CSV column names
├── requirements.txt        # Python dependencies
├── conversations.json      # TinyDB persistent conversation store
├── BooksDataset.csv        # Kaggle book dataset (90 usable entries)
│
├── src/
│   ├── config.py           # API clients, constants, system prompt, validation
│   ├── embedding.py        # Cohere embedding generation (documents + queries)
│   ├── generation.py       # Format context + call Groq LLM
│   ├── memory.py           # TinyDB CRUD — save, search, clear, summarise turns
│   ├── rag_pipeline.py     # Orchestrates retrieval → augmentation → generation → memory
│   └── retrieval.py        # Qdrant setup, upsert, and cosine similarity search
│
└── rag_frontend/
    ├── Athenaeum RAG Console.html   # Entry point — open this or visit localhost:8000
    ├── app.jsx             # App shell, navigation, top-level state
    ├── chat.jsx            # Chat interface with SSE streaming
    ├── data.jsx            # API utility functions (no mock data)
    ├── history.jsx         # Conversation history browser
    ├── library.jsx         # Book explorer (grid/list)
    ├── status.jsx          # System health dashboard
    ├── icons.jsx           # SVG icon library
    ├── tweaks-panel.jsx    # Draggable settings panel
    ├── styles-core.css     # Design system, typography, layout tokens
    └── styles-views.css    # View-specific styles
```

---

## How RAG Works Here

### Step 1 — Indexing (on server startup)

`data.py` loads `BooksDataset.csv` and filters out any row missing a title, author, description, or publish date. The resulting ~90 books are embedded in a single Cohere API call (batch size 100), and the vectors are upserted into a Qdrant collection named `my_books` with 1024-dimensional cosine-similarity vectors.

### Step 2 — Query (on each user message)

```
User question
    │
    ▼
embed_query(question)           # Cohere search_query embedding
    │
    ▼
search_documents(query, k=3)    # Qdrant cosine search, filters score < 0.1
    │
    ▼
format_documents(hits)          # "- Title (Year): Description\n..."
    │
    ▼
get_recent_turns(limit=5)       # Last 5 Q&A pairs from TinyDB
    │
    ▼
generate_answer(question,       # Groq LLaMA 3.3 70B, temp=0.7, max=500 tokens
    retrieved_docs,
    conversation_context)
    │
    ▼
memory.save_turn(q, answer)     # Persist to TinyDB
    │
    ▼
Stream tokens to browser        # SSE: metadata → tokens → complete
```

### Step 3 — Streaming response format (SSE)

The `/api/chat/stream` endpoint sends three event types:

```
data: {"type": "metadata", "data": {"question": "...", "sources": [...]}}

data: {"type": "token", "data": "chunk of answer text"}
data: {"type": "token", "data": "next chunk..."}
...

data: {"type": "complete"}
```

The frontend accumulates tokens in a closure variable and calls `setMessages` on every chunk so the answer appears word-by-word in the UI.

---

## CORS Configuration

**Yes — CORS is fully enabled.** It is configured in `api.py` using FastAPI's `CORSMiddleware`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Any origin can call the API
    allow_credentials=True,
    allow_methods=["*"],       # GET, POST, DELETE, OPTIONS, etc.
    allow_headers=["*"],       # Any request header allowed
)
```

This means the API accepts requests from any domain. This is intentional for local development. **Before deploying to production, restrict `allow_origins` to your actual frontend domain**, for example:

```python
allow_origins=["https://yourdomain.com"]
```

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

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_cohere_key_here
GROQ_API_KEY=your_groq_key_here
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_key_here
```

### 4. Verify your dataset

Ensure `BooksDataset.csv` is in the project root. It should have these columns:

```
Title | Authors | Description | Publish Date (Year)
```

---

## Running the Application

### Web UI (recommended)

```bash
uvicorn api:app --reload
```

Then open **`http://localhost:8000`** in your browser. The server serves the React frontend and all static assets automatically. No npm, no build step.

On first startup, the server will:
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

## API Reference

All endpoints are documented interactively at **`http://localhost:8000/docs`**.

### `POST /api/chat`
Full response (non-streaming).

**Request:**
```json
{ "question": "What books discuss leadership?", "search_limit": 3 }
```

**Response:**
```json
{
  "question": "What books discuss leadership?",
  "answer": "Based on your corpus...",
  "sources": [
    {
      "title": "High Output Management",
      "author": "Andrew S. Grove",
      "year": 1983,
      "similarity_score": 0.89,
      "description": "..."
    }
  ]
}
```

### `POST /api/chat/stream`
Server-Sent Events streaming. Same request body as `/api/chat`. Returns SSE stream (see [streaming format](#step-3--streaming-response-format-sse) above).

### `GET /api/conversations`
Returns all saved conversation turns.

Optional query param: `?limit=10` for most recent N turns.

### `POST /api/conversations/search`
Search conversation history by keyword (case-insensitive, searches questions and answers).

```json
{ "keyword": "leadership" }
```

### `DELETE /api/conversations`
Permanently clears all conversation history from TinyDB.

### `GET /api/books`
Returns all indexed books.

Optional: `?limit=20&offset=0` for pagination.

### `GET /api/books/count`
```json
{ "total": 90, "message": "90 books indexed" }
```

### `GET /api/system/status`
```json
{
  "status": "healthy",
  "db_connected": true,
  "books_indexed": 90,
  "vector_db_ready": true,
  "conversations_count": 12,
  "uptime_seconds": 3600.5,
  "api_version": "1.0.0"
}
```

---

## Frontend Views

The frontend is a single-page React app (Babel transpiled, no bundler) with four views:

| View | Route | Description |
|---|---|---|
| **Conversation** | default | Chat interface with SSE streaming, source cards, turn history |
| **Library** | sidebar → Library | Browse all 90 indexed books, search, sort, detail drawer |
| **History** | sidebar → History | Browse and search persistent Q&A turns, resume any thread |
| **System** | sidebar → System | Live health dashboard (Qdrant, pipeline, uptime) |

**Tweaks panel** (bottom-right corner): accent color (Amber / Emerald / Ink), layout density, status bar toggle.

---

## Configuration Reference

All constants live in `src/config.py`:

| Constant | Default | Description |
|---|---|---|
| `COLLECTION_NAME` | `my_books` | Qdrant collection name |
| `VECTOR_DIMENSION` | `1024` | Cohere embed-english-v3.0 output size |
| `SIMILARITY_METRIC` | `cosine` | Vector distance metric |
| `EMBEDDING_MODEL` | `embed-english-v3.0` | Cohere model |
| `EMBEDDING_BATCH_SIZE` | `100` | Documents per Cohere API call |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `LLM_TEMPERATURE` | `0.7` | Generation temperature |
| `LLM_MAX_TOKENS` | `500` | Max tokens per response |
| `SEARCH_LIMIT` | `3` | Default books retrieved per query |
| `MIN_SIMILARITY_SCORE` | `0.1` | Minimum cosine score to include a result |
| `MEMORY_DB_PATH` | `conversations.json` | TinyDB file path |
| `MEMORY_RECENT_LIMIT` | `5` | Conversation turns fed as context to LLM |

---

## Data Pipeline

`data_loader.py` applies strict filtering — any book missing **Title**, **Authors**, **Description**, or **Publish Date** is skipped entirely. This ensures only high-quality, fully-described books are embedded.

From the original Kaggle dataset of 204 entries, **90 books pass the filter** (114 skipped due to null fields).

Each book is stored in Qdrant with this payload:

```json
{
  "name": "Book Title",
  "author": "Author Name",
  "year": 2001,
  "description": "Full book description text..."
}
```

The description field is what gets embedded and searched — Cohere encodes its semantic meaning into a 1024-dimensional vector, and Qdrant finds the nearest vectors to any query.
