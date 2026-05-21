"""
Tests for api.py endpoints.

The RAG pipeline, vector DB, and all external services are mocked so these
tests run without any API keys or network access.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Patch everything external before importing the app
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with all startup side-effects mocked out.
    validate_config, setup_vector_database, and RAGPipeline are patched
    so the lifespan handler completes without real API calls.
    """
    mock_pipeline = MagicMock()
    mock_pipeline.memory.get_summary.return_value = {"total_turns": 5}
    mock_pipeline.memory.get_recent_turns.return_value = []
    mock_pipeline.memory.get_all_turns.return_value = []
    mock_pipeline.memory.search_by_keyword.return_value = []
    mock_pipeline.memory.clear_history.return_value = 0

    with (
        patch("api.validate_config", return_value=True),
        patch("api.setup_vector_database"),
        patch("api.RAGPipeline", return_value=mock_pipeline),
    ):
        from api import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ---------------------------------------------------------------------------
# GET /api/system/status
# ---------------------------------------------------------------------------

def test_status_healthy(client):
    resp = client.get("/api/system/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["vector_db_ready"] is True
    assert "books_indexed" in data


# ---------------------------------------------------------------------------
# GET /api/books
# ---------------------------------------------------------------------------

def test_get_books_returns_list(client):
    resp = client.get("/api/books")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_get_books_pagination(client):
    resp = client.get("/api/books?limit=2&offset=0")
    assert resp.status_code == 200
    assert len(resp.json()) <= 2


# ---------------------------------------------------------------------------
# GET /api/books/count
# ---------------------------------------------------------------------------

def test_get_books_count(client):
    resp = client.get("/api/books/count")
    assert resp.status_code == 200
    assert "total" in resp.json()


# ---------------------------------------------------------------------------
# GET /api/conversations
# ---------------------------------------------------------------------------

def test_get_conversations_empty(client):
    resp = client.get("/api/conversations")
    assert resp.status_code == 200
    assert resp.json() == []


# ---------------------------------------------------------------------------
# POST /api/conversations/search
# ---------------------------------------------------------------------------

def test_search_conversations(client):
    resp = client.post("/api/conversations/search", json={"keyword": "AI"})
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_search_conversations_missing_keyword(client):
    resp = client.post("/api/conversations/search", json={})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# DELETE /api/conversations
# ---------------------------------------------------------------------------

def test_clear_conversations(client):
    resp = client.delete("/api/conversations")
    assert resp.status_code == 200
    assert "count" in resp.json()


# ---------------------------------------------------------------------------
# POST /api/books/ingest  (mocks ingest_book)
# ---------------------------------------------------------------------------

def test_ingest_book_success(client):
    with patch("api.ingest_book", return_value=99):
        resp = client.post("/api/books/ingest", json={
            "name": "Test Book",
            "author": "Test Author",
            "year": 2020,
            "description": "A test book description that is long enough to pass validation.",
        })
    assert resp.status_code == 200
    data = resp.json()
    assert data["doc_id"] == 99
    assert "Test Book" in data["message"]


def test_ingest_book_missing_fields(client):
    resp = client.post("/api/books/ingest", json={"name": "Incomplete"})
    assert resp.status_code == 422


def test_ingest_book_description_too_short(client):
    resp = client.post("/api/books/ingest", json={
        "name": "Book",
        "author": "Author",
        "year": 2020,
        "description": "Too short",
    })
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /api/eval/status
# ---------------------------------------------------------------------------

def test_eval_status_initial(client):
    resp = client.get("/api/eval/status")
    assert resp.status_code == 200
    assert "status" in resp.json()
