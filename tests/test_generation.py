"""
Tests for src/generation.py

format_documents is pure — tested directly.
generate_answer calls Groq — tested with a mock client.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.generation import format_documents, generate_answer


# ---------------------------------------------------------------------------
# format_documents
# ---------------------------------------------------------------------------

def _make_hit(name, year, description, author="Test Author"):
    hit = MagicMock()
    hit.payload = {"name": name, "year": year, "description": description, "author": author}
    return hit


def test_format_documents_single():
    hits = [_make_hit("Dune", 1965, "A desert planet saga.")]
    result = format_documents(hits)
    assert "Dune" in result
    assert "1965" in result
    assert "desert planet" in result


def test_format_documents_multiple():
    hits = [
        _make_hit("Book A", 2000, "Description A."),
        _make_hit("Book B", 2010, "Description B."),
    ]
    result = format_documents(hits)
    assert result.count("- ") == 2
    assert "Book A" in result
    assert "Book B" in result


def test_format_documents_empty_returns_no_documents():
    result = format_documents([])
    assert result == "No documents provided."


def test_format_documents_missing_field_raises():
    hit = MagicMock()
    hit.payload = {"name": "Incomplete"}  # missing year and description
    with pytest.raises(Exception):
        format_documents([hit])


# ---------------------------------------------------------------------------
# generate_answer  (mocks Groq)
# ---------------------------------------------------------------------------

def _mock_groq_client(reply: str):
    msg = MagicMock()
    msg.content = reply
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    client = MagicMock()
    client.chat.completions.create.return_value = response
    return client


def test_generate_answer_returns_string():
    with patch("src.generation.get_groq_client", return_value=_mock_groq_client("Here is the answer.")):
        answer = generate_answer("What is AI?", "- Book A (2000): About AI.")
    assert answer == "Here is the answer."


def test_generate_answer_includes_language_instruction_for_non_english():
    mock_client = _mock_groq_client("Voici la réponse.")
    with patch("src.generation.get_groq_client", return_value=mock_client):
        generate_answer("Qu'est-ce que l'IA?", "- Book (2000): About AI.", language="fr")

    call_args = mock_client.chat.completions.create.call_args
    system_content = call_args.kwargs["messages"][0]["content"]
    assert "French" in system_content
    assert "Do NOT respond in English" in system_content


def test_generate_answer_no_language_instruction_for_english():
    mock_client = _mock_groq_client("The answer.")
    with patch("src.generation.get_groq_client", return_value=mock_client):
        generate_answer("What is AI?", "- Book (2000): Desc.", language="en")

    call_args = mock_client.chat.completions.create.call_args
    system_content = call_args.kwargs["messages"][0]["content"]
    assert "Do NOT respond in English" not in system_content


def test_generate_answer_raises_on_empty_question():
    with pytest.raises(ValueError):
        generate_answer("", "- Book (2000): Desc.")


def test_generate_answer_raises_on_empty_docs():
    with pytest.raises(ValueError):
        generate_answer("What is AI?", "")
