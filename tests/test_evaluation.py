"""
Tests for src/evaluation.py

Pure math functions are tested directly.
Functions that call external APIs (Cohere, Groq) are tested with mocks.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.evaluation import (
    _cosine,
    compute_context_relevance,
    compute_answer_relevance,
    compute_faithfulness,
    evaluate_response,
)


# ---------------------------------------------------------------------------
# compute_context_relevance
# ---------------------------------------------------------------------------

def test_context_relevance_normal():
    assert compute_context_relevance([0.8, 0.6, 0.7]) == pytest.approx(0.7, abs=1e-4)


def test_context_relevance_single():
    assert compute_context_relevance([0.9]) == 0.9


def test_context_relevance_empty():
    assert compute_context_relevance([]) == 0.0


# ---------------------------------------------------------------------------
# _cosine
# ---------------------------------------------------------------------------

def test_cosine_identical_vectors():
    v = [1.0, 0.0, 0.0]
    assert _cosine(v, v) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors():
    assert _cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_opposite_vectors():
    assert _cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_zero_vector():
    assert _cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


# ---------------------------------------------------------------------------
# compute_answer_relevance  (mocks Cohere)
# ---------------------------------------------------------------------------

def test_answer_relevance_high_similarity():
    fake_embeddings = [[1.0, 0.0], [1.0, 0.0]]  # identical → cosine = 1.0
    with patch("src.embedding.get_cohere_embeddings", return_value=fake_embeddings):
        score = compute_answer_relevance("What is AI?", "AI is artificial intelligence.")
    assert score == pytest.approx(1.0)


def test_answer_relevance_returns_zero_on_error():
    with patch("src.embedding.get_cohere_embeddings", side_effect=Exception("API error")):
        score = compute_answer_relevance("question", "answer")
    assert score == 0.0


# ---------------------------------------------------------------------------
# compute_faithfulness  (mocks Groq)
# ---------------------------------------------------------------------------

def _mock_groq_response(text: str):
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    return response


@pytest.mark.parametrize("llm_reply,expected", [
    ("Faithful",   "faithful"),
    ("Partial",    "partial"),
    ("Unfaithful", "unfaithful"),
])
def test_faithfulness_labels(llm_reply, expected):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_groq_response(llm_reply)
    with patch("src.config.get_groq_client", return_value=mock_client):
        result = compute_faithfulness("q", "a", "context")
    assert result == expected


def test_faithfulness_returns_unknown_on_error():
    with patch("src.config.get_groq_client", side_effect=Exception("timeout")):
        result = compute_faithfulness("q", "a", "context")
    assert result == "unknown"


# ---------------------------------------------------------------------------
# evaluate_response  (integration of the three metrics)
# ---------------------------------------------------------------------------

def test_evaluate_response_shape():
    fake_hit = MagicMock()
    fake_hit.score = 0.75

    with (
        patch("src.embedding.get_cohere_embeddings", return_value=[[1.0, 0.0], [1.0, 0.0]]),
        patch("src.config.get_groq_client", return_value=MagicMock(
            chat=MagicMock(completions=MagicMock(
                create=MagicMock(return_value=_mock_groq_response("Faithful"))
            ))
        )),
    ):
        result = evaluate_response("question", "answer", [fake_hit], "context")

    assert "context_relevance" in result
    assert "answer_relevance" in result
    assert "faithfulness" in result
    assert result["context_relevance"] == pytest.approx(0.75)
