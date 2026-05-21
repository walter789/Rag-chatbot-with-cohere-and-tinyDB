"""

Provides REST API endpoints:
- POST /api/chat - Single question with full response
- POST /api/chat/stream - Stream LLM tokens as they're generated
- GET /api/conversations - Get all conversation history
- POST /api/conversations/search - Search past conversations by keyword
- DELETE /api/conversations - Clear all conversation history
- GET /api/books - Browse all indexed books
- GET /api/system/status - Health check and system metrics

CORS enabled for frontend integration with error handling and validation.
"""

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict

from data import documents
from src.config import validate_config
from src.retrieval import setup_vector_database, search_and_rerank, ingest_book
from src.rag_pipeline import RAGPipeline
from src.language import detect_language
from src.evaluation import evaluate_response

# ====================
# LOGGING SETUP
# ====================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)

logger = logging.getLogger(__name__)

# ====================
# GLOBAL STATE
# ====================

# RAG Pipeline instance (initialized on startup)
rag_pipeline: Optional[RAGPipeline] = None
vector_db_ready: bool = False

# RAGAS batch evaluation state (single-instance; fine for portfolio/dev use)
ragas_eval_state: dict = {"status": "idle", "result": None, "error": None, "started_at": None}

# ====================
# PYDANTIC MODELS
# ====================

class ChatRequest(BaseModel):
    """Request for chat endpoint."""
    question: str = Field(..., min_length=1, max_length=1000, description="User's question")
    search_limit: Optional[int] = Field(default=3, ge=1, le=10, description="Number of books to retrieve")

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "question": "What books discuss technology adoption?",
                "search_limit": 3
            }
        }
    )


class SearchRequest(BaseModel):
    """Request for conversation search endpoint."""
    keyword: str = Field(..., min_length=1, max_length=100, description="Search keyword")

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "keyword": "alien"
            }
        }
    )


class SourceBook(BaseModel):
    """Retrieved source book in response."""
    title: str
    author: str
    year: int
    similarity_score: float = Field(..., ge=0, le=1, description="Cosine similarity (0-1)")
    description: Optional[str] = None

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "title": "Inside the Tornado",
                "author": "Geoffrey Moore",
                "year": 1995,
                "similarity_score": 0.892,
                "description": "Marketing strategies for technology..."
            }
        }
    )


class ChatResponse(BaseModel):
    """Response from chat endpoint."""
    question: str
    answer: str
    sources: List[SourceBook] = Field(default_factory=list, description="Retrieved books used for answer")
    conversation_id: Optional[str] = None

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "question": "What books discuss technology?",
                "answer": "Based on your collection, 'Inside the Tornado' covers...",
                "sources": [
                    {
                        "title": "Inside the Tornado",
                        "author": "Geoffrey Moore",
                        "year": 1995,
                        "similarity_score": 0.892,
                        "description": "Marketing strategies..."
                    }
                ],
                "conversation_id": "abc-123"
            }
        }
    )


class ConversationTurn(BaseModel):
    """Single conversation turn."""
    id: str
    question: str
    answer: str
    timestamp: str

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "id": "uuid-here",
                "question": "What is AI?",
                "answer": "AI is artificial intelligence...",
                "timestamp": "2026-05-15T20:33:11.807Z"
            }
        }
    )


class SystemStatus(BaseModel):
    """System health and status information."""
    status: str = Field(default="healthy", description="System status: healthy, degraded, error")
    db_connected: bool
    books_indexed: int
    vector_db_ready: bool
    conversations_count: int
    uptime_seconds: Optional[float] = None
    api_version: str = "1.0.0"

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "db_connected": True,
                "books_indexed": 90,
                "vector_db_ready": True,
                "conversations_count": 42,
                "api_version": "1.0.0"
            }
        }
    )


class BookInfo(BaseModel):
    """Book information."""
    name: str
    author: str
    year: int
    description: str

    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "name": "Inside the Tornado",
                "author": "Geoffrey Moore",
                "year": 1995,
                "description": "Marketing strategies for technology adoption..."
            }
        }
    )


# ====================
# STARTUP & SHUTDOWN
# ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI.
    Handles startup and shutdown events.
    """
    # STARTUP
    logger.info("=" * 50)
    logger.info("Starting RAG Chatbot API Server")
    logger.info("=" * 50)
    
    try:
        # Validate configuration
        logger.info("Validating configuration...")
        if not validate_config():
            logger.error("Configuration validation failed")
            raise RuntimeError("API keys not configured. Check your .env file.")
        
        logger.info("✓ Configuration validated")
        
        # Initialize RAG Pipeline
        global rag_pipeline, vector_db_ready
        logger.info("Initializing RAG Pipeline...")
        rag_pipeline = RAGPipeline(
            memory_db_path="conversations.json",
            use_memory=True
        )
        logger.info("✓ RAG Pipeline initialized")
        
        # Setup vector database (one-time)
        logger.info("Setting up vector database...")
        setup_vector_database(documents)
        vector_db_ready = True
        logger.info("✓ Vector database ready")
        
        logger.info("=" * 50)
        logger.info("✓ Server startup complete")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}")
        raise
    
    yield
    
    # SHUTDOWN
    logger.info("Shutting down server...")
    logger.info("✓ Server shutdown complete")


# ====================
# FASTAPI APP
# ====================

app = FastAPI(
    title="RAG Chatbot API",
    description="Production-grade RAG (Retrieval-Augmented Generation) chatbot with conversation memory",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ====================
# HELPER FUNCTIONS
# ====================

def _ensure_pipeline():
    """Ensure RAG pipeline is initialized."""
    if rag_pipeline is None:
        logger.error("RAG pipeline not initialized")
        raise HTTPException(
            status_code=503,
            detail="Service not ready. RAG pipeline not initialized."
        )
    return rag_pipeline


async def _stream_groq_response(question: str, search_limit: int = 3):
    """
    Stream LLM response tokens from Groq API.
    
    This generator yields tokens as they're received, allowing the
    frontend to display streaming text in real-time.
    """
    try:
        pipeline = _ensure_pipeline()
        
        # Step 1: Retrieve + rerank documents
        from src.generation import format_documents

        logger.info(f"Retrieving and reranking documents for: {question[:50]}...")
        hits = search_and_rerank(question, final_limit=search_limit)

        if not hits:
            msg = (
                "No books in the corpus match your question closely enough. "
                "Try rephrasing, or ask about a different topic."
            )
            yield f'data: {json.dumps({"error": msg})}\n\n'
            return

        # Step 2: Format documents
        retrieved_docs = format_documents(hits)
        retrieved_books = [hit.payload['name'] for hit in hits]
        search_scores = [hit.score for hit in hits]

        # Detect query language for multilingual response
        detected_language = detect_language(question)
        logger.info(f"Detected language: {detected_language}")

        # Build metadata response with full source info
        sources = []
        for hit in hits:
            sources.append({
                "title": hit.payload.get('name', ''),
                "author": hit.payload.get('author', ''),
                "year": hit.payload.get('year', 0),
                "similarity_score": float(hit.score),
                "description": hit.payload.get('description', ''),
            })
        metadata = {"question": question, "sources": sources, "detected_language": detected_language}
        yield f'data: {json.dumps({"type": "metadata", "data": metadata})}\n\n'

        # Step 3: Get conversation context
        conversation_context = None
        if pipeline.memory:
            recent_turns = pipeline.memory.get_recent_turns(limit=5)
            conversation_context = pipeline.memory.format_for_context(recent_turns)

        # Step 4: Stream tokens in real-time from Groq, collect for eval/memory
        from src.generation import generate_answer_stream

        logger.info("Streaming tokens from Groq...")
        collected_tokens = []
        for token in generate_answer_stream(
            question, retrieved_docs, conversation_context, language=detected_language
        ):
            collected_tokens.append(token)
            yield f'data: {json.dumps({"type": "token", "data": token})}\n\n'

        full_answer = "".join(collected_tokens)
        logger.info(f"Streaming complete ({len(full_answer)} chars)")

        # Step 5: Evaluate response quality on the full collected answer (non-fatal)
        eval_metrics = None
        try:
            eval_metrics = evaluate_response(question, full_answer, hits, retrieved_docs)
        except Exception as eval_err:
            logger.warning(f"Evaluation failed (non-fatal): {eval_err}")

        # Save to memory with eval data
        if pipeline.memory:
            pipeline.memory.save_turn(question, full_answer, eval_metrics=eval_metrics)

        if eval_metrics:
            yield f'data: {json.dumps({"type": "eval", "data": eval_metrics})}\n\n'

        yield f'data: {json.dumps({"type": "complete"})}\n\n'
        
    except Exception as e:
        logger.error(f"Streaming error: {str(e)}")
        yield f'data: {{"error": "{str(e)}"}}\n\n'


# ====================
# API ENDPOINTS
# ====================

@app.get("/", tags=["Frontend"], include_in_schema=False)
async def root():
    """Root endpoint - serves frontend HTML."""
    import os
    html_path = os.path.join("rag_frontend", "Athenaeum RAG Console.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except Exception as e:
        logger.error(f"Error reading frontend: {str(e)}")
    return {
        "message": "RAG Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "chat": "POST /api/chat",
            "chat_stream": "POST /api/chat/stream",
            "conversations": "GET /api/conversations",
            "search_conversations": "POST /api/conversations/search",
            "clear_conversations": "DELETE /api/conversations",
            "books": "GET /api/books",
            "status": "GET /api/system/status"
        }
    }


@app.get("/api/system/status", response_model=SystemStatus, tags=["System"])
async def get_system_status():
    """
    Get system health and status.
    
    Returns information about:
    - Database connection
    - Books indexed
    - Vector DB readiness
    - Conversation count
    """
    try:
        pipeline = _ensure_pipeline()
        
        stats = pipeline.get_memory_stats() if pipeline.memory else {}
        conversation_count = stats.get('total_turns', 0)
        
        return SystemStatus(
            status="healthy" if vector_db_ready else "degraded",
            db_connected=True,
            books_indexed=len(documents),
            vector_db_ready=vector_db_ready,
            conversations_count=conversation_count
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Status check error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Chat endpoint - get answer to a question.
    
    Returns:
    - The user's question
    - The AI-generated answer (grounded in books)
    - Source books used for the answer
    - Similarity scores
    
    This endpoint returns the full response at once.
    For streaming responses, use `/api/chat/stream`.
    """
    try:
        logger.info(f"Chat request: {request.question[:50]}...")
        pipeline = _ensure_pipeline()
        
        # Run RAG pipeline
        result = pipeline.process(request.question, search_limit=request.search_limit)
        
        # Format response with sources
        sources = []
        for i, book_title in enumerate(result['retrieved_books']):
            # Find book details from documents
            book = next((d for d in documents if d['name'] == book_title), None)
            if book:
                sources.append(
                    SourceBook(
                        title=book['name'],
                        author=book['author'],
                        year=book['year'],
                        similarity_score=float(result['search_scores'][i]),
                        description=book['description'][:200] + "..." if len(book['description']) > 200 else book['description']
                    )
                )
        
        return ChatResponse(
            question=request.question,
            answer=result['answer'],
            sources=sources
        )
    
    except ValueError as e:
        logger.warning(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint - stream LLM tokens in real-time.
    
    Returns Server-Sent Events (SSE) stream with:
    - metadata: Retrieved books and metadata
    - token: Individual text chunks
    - complete: When streaming is done
    
    Frontend receives as EventSource:
    ```javascript
    const source = new EventSource('/api/chat/stream?question=...');
    source.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === 'token') {
            document.body.textContent += msg.data;
        }
    };
    ```
    """
    try:
        logger.info(f"Stream chat request: {request.question[:50]}...")
        
        return StreamingResponse(
            _stream_groq_response(request.question, request.search_limit),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.error(f"Stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/conversations", response_model=List[ConversationTurn], tags=["Memory"])
async def get_conversations(limit: Optional[int] = Query(None, ge=1, le=100)):
    """
    Get conversation history.
    
    Returns all saved conversations or limit to N most recent.
    
    Query Parameters:
    - limit: Maximum number of conversations to return (1-100)
    """
    try:
        pipeline = _ensure_pipeline()
        
        if not pipeline.memory:
            raise HTTPException(status_code=400, detail="Memory is disabled")
        
        if limit:
            turns = pipeline.memory.get_recent_turns(limit=limit)
        else:
            turns = pipeline.memory.get_all_turns()
        
        return [
            ConversationTurn(
                id=turn['id'],
                question=turn['question'],
                answer=turn['answer'],
                timestamp=turn['timestamp']
            )
            for turn in turns
        ]
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Conversation retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/conversations/search", response_model=List[ConversationTurn], tags=["Memory"])
async def search_conversations(request: SearchRequest):
    """
    Search conversation history by keyword.
    
    Searches both questions and answers for the keyword (case-insensitive).
    """
    try:
        logger.info(f"Searching conversations for: {request.keyword}")
        pipeline = _ensure_pipeline()
        
        if not pipeline.memory:
            raise HTTPException(status_code=400, detail="Memory is disabled")
        
        results = pipeline.memory.search_by_keyword(request.keyword)
        
        return [
            ConversationTurn(
                id=turn['id'],
                question=turn['question'],
                answer=turn['answer'],
                timestamp=turn['timestamp']
            )
            for turn in results
        ]
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/conversations", tags=["Memory"])
async def clear_conversations():
    """
    Clear all conversation history.
    
    WARNING: This permanently deletes all saved conversations.
    """
    try:
        pipeline = _ensure_pipeline()
        
        if not pipeline.memory:
            raise HTTPException(status_code=400, detail="Memory is disabled")
        
        count = pipeline.memory.clear_history()
        
        return {
            "message": f"Cleared {count} conversations",
            "count": count
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Clear memory error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/books", response_model=List[BookInfo], tags=["Data"])
async def get_books(
    limit: Optional[int] = Query(None, ge=1, le=100),
    offset: Optional[int] = Query(0, ge=0)
):
    """
    Browse all indexed books.
    
    Query Parameters:
    - limit: Maximum number of books to return (1-100)
    - offset: Skip first N books for pagination
    """
    try:
        books = documents[offset:]
        
        if limit:
            books = books[:limit]
        
        return [
            BookInfo(
                name=book['name'],
                author=book['author'],
                year=book['year'],
                description=book['description']
            )
            for book in books
        ]
    
    except Exception as e:
        logger.error(f"Books retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/books/count", tags=["Data"])
async def get_books_count():
    """Get total number of indexed books."""
    return {
        "total": len(documents),
        "message": f"{len(documents)} books indexed"
    }


class BookIngestRequest(BaseModel):
    """Request body for live book ingestion."""
    name: str = Field(..., min_length=1, max_length=300)
    author: str = Field(..., min_length=1, max_length=200)
    year: int = Field(..., ge=1000, le=2030)
    description: str = Field(..., min_length=20, max_length=2000)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Thinking, Fast and Slow",
                "author": "Daniel Kahneman",
                "year": 2011,
                "description": "A landmark book on the two systems that drive the way we think."
            }
        }
    )


@app.post("/api/books/ingest", tags=["Data"])
async def ingest_book_endpoint(request: BookIngestRequest):
    """
    Embed and index a new book into Qdrant without restarting the server.

    The book is immediately available for semantic search after this call returns.
    It is also appended to the in-memory books list so GET /api/books reflects it.
    """
    if not vector_db_ready:
        raise HTTPException(status_code=503, detail="Vector database not ready.")

    try:
        document = {
            "name": request.name,
            "author": request.author,
            "year": request.year,
            "description": request.description,
        }
        doc_id = ingest_book(document)
        documents.append(document)
        logger.info(f"Live-ingested book '{request.name}' (doc_id={doc_id})")
        return {
            "message": f"'{request.name}' indexed successfully.",
            "doc_id": doc_id,
            "books_indexed": len(documents),
        }
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ====================
# ERROR HANDLERS
# ====================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.error(f"HTTP Exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": True, "status_code": exc.status_code, "detail": exc.detail},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unexpected error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": True, "status_code": 500, "detail": "Internal server error"},
    )


# ====================
# RAGAS BATCH EVAL
# ====================

async def _run_ragas_background(limit: int) -> None:
    """Background task: retrieve recent conversations, re-fetch contexts, run RAGAS."""
    global ragas_eval_state
    try:
        pipeline = _ensure_pipeline()
        from src.rag_evaluator import run_ragas_evaluation

        turns = pipeline.memory.get_recent_turns(limit=limit)
        if not turns:
            ragas_eval_state.update({"status": "idle", "error": "No conversations to evaluate.", "result": None})
            return

        questions, answers, contexts_list = [], [], []
        for turn in turns:
            hits = search_and_rerank(turn["question"], final_limit=3)
            contexts = [h.payload.get("description", "") for h in hits if h.payload.get("description")]
            if contexts:
                questions.append(turn["question"])
                answers.append(turn["answer"])
                contexts_list.append(contexts)

        if not questions:
            ragas_eval_state.update({"status": "idle", "error": "Could not retrieve contexts for any turn.", "result": None})
            return

        logger.info(f"Running RAGAS on {len(questions)} samples…")
        # run_ragas_evaluation is sync+blocking — run in a thread to avoid blocking the event loop
        result = await asyncio.to_thread(run_ragas_evaluation, questions, answers, contexts_list)
        ragas_eval_state.update({"status": "done", "result": result, "error": None})
        logger.info("RAGAS evaluation complete")

    except Exception as e:
        logger.error(f"RAGAS background task failed: {e}")
        ragas_eval_state.update({"status": "error", "error": str(e), "result": None})


class RagasEvalRequest(BaseModel):
    limit: int = Field(default=10, ge=1, le=50, description="Number of recent conversation turns to evaluate")


@app.post("/api/eval/batch", tags=["Evaluation"])
async def start_ragas_eval(request: RagasEvalRequest, background_tasks: BackgroundTasks):
    """
    Start a RAGAS batch evaluation on the last N conversation turns.

    Runs asynchronously — poll GET /api/eval/status for progress and results.
    RAGAS makes multiple LLM calls per sample; expect 30-120 seconds for 10 turns.
    """
    global ragas_eval_state
    if ragas_eval_state["status"] == "running":
        raise HTTPException(status_code=409, detail="Evaluation already running. Check /api/eval/status.")

    ragas_eval_state = {
        "status": "running",
        "result": None,
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    background_tasks.add_task(_run_ragas_background, request.limit)
    return {"status": "started", "message": f"RAGAS evaluation started for last {request.limit} turns."}


@app.get("/api/eval/status", tags=["Evaluation"])
async def get_ragas_eval_status():
    """
    Get the status and results of the most recent RAGAS batch evaluation.

    status values: "idle" | "running" | "done" | "error"
    result (when done): {avg_faithfulness, avg_answer_relevancy, num_samples, scores[]}
    """
    return ragas_eval_state


# ====================
# EVAL ENDPOINT
# ====================

class EvalStats(BaseModel):
    """Aggregate RAG evaluation statistics from recent conversations."""
    total_evaluated: int
    avg_context_relevance: Optional[float] = None
    avg_answer_relevance: Optional[float] = None
    faithfulness_breakdown: dict = Field(default_factory=dict)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "total_evaluated": 15,
                "avg_context_relevance": 0.72,
                "avg_answer_relevance": 0.84,
                "faithfulness_breakdown": {"faithful": 12, "partial": 2, "unfaithful": 1, "unknown": 0}
            }
        }
    )


@app.get("/api/eval/history", response_model=EvalStats, tags=["Evaluation"])
async def get_eval_history(limit: Optional[int] = Query(default=20, ge=1, le=100)):
    """
    Get aggregate RAG evaluation statistics from recent conversations.

    Only includes turns that have been evaluated (turns without eval data are skipped).
    """
    try:
        pipeline = _ensure_pipeline()
        if not pipeline.memory:
            raise HTTPException(status_code=400, detail="Memory is disabled")

        turns = pipeline.memory.get_recent_turns(limit=limit)
        evaluated = [t for t in turns if 'eval' in t]

        if not evaluated:
            return EvalStats(total_evaluated=0, faithfulness_breakdown={})

        ctx_scores = [t['eval']['context_relevance'] for t in evaluated
                      if t['eval'].get('context_relevance') is not None]
        ans_scores = [t['eval']['answer_relevance'] for t in evaluated
                      if t['eval'].get('answer_relevance') is not None]

        faith_counts: dict = {"faithful": 0, "partial": 0, "unfaithful": 0, "unknown": 0}
        for t in evaluated:
            label = t['eval'].get('faithfulness', 'unknown')
            faith_counts[label] = faith_counts.get(label, 0) + 1

        return EvalStats(
            total_evaluated=len(evaluated),
            avg_context_relevance=round(sum(ctx_scores) / len(ctx_scores), 4) if ctx_scores else None,
            avg_answer_relevance=round(sum(ans_scores) / len(ans_scores), 4) if ans_scores else None,
            faithfulness_breakdown=faith_counts,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Eval history error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Serve CSS/JSX/static assets from rag_frontend/ — must be mounted AFTER all API routes
from fastapi.staticfiles import StaticFiles
# Mount at /ui (not /) so FastAPI's /docs and /openapi.json routes are never shadowed
app.mount("/ui", StaticFiles(directory="rag_frontend"), name="frontend")


# ====================
# ENTRY POINT
# ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )