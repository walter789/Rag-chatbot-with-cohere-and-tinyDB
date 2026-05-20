"""
src/evaluation.py
Lightweight RAG evaluation metrics — no RAGAS or heavy ML dependencies.

Three metrics:
  1. context_relevance  — average Qdrant similarity score of retrieved docs
  2. answer_relevance   — cosine similarity between question and answer embeddings
  3. faithfulness       — Groq LLM judge checking groundedness
"""

import logging
import math
from typing import List

logger = logging.getLogger(__name__)


def compute_context_relevance(hit_scores: List[float]) -> float:
    """Average of Qdrant cosine similarity scores for retrieved documents."""
    if not hit_scores:
        return 0.0
    return round(sum(hit_scores) / len(hit_scores), 4)


def _cosine(a: List[float], b: List[float]) -> float:
    """Pure-Python cosine similarity — avoids numpy dependency."""
    dot = sum(x * y for x, y in zip(a, b))
    ma = math.sqrt(sum(x * x for x in a))
    mb = math.sqrt(sum(x * x for x in b))
    if ma == 0 or mb == 0:
        return 0.0
    return dot / (ma * mb)


def compute_answer_relevance(question: str, answer: str) -> float:
    """
    Cosine similarity between question and answer embeddings.
    Measures whether the answer is topically aligned with the question.
    """
    try:
        from src.embedding import get_cohere_embeddings
        embs = get_cohere_embeddings([question, answer], input_type="search_query")
        return round(_cosine(embs[0], embs[1]), 4)
    except Exception as e:
        logger.warning(f"Answer relevance computation failed: {e}")
        return 0.0


def compute_faithfulness(question: str, answer: str, context: str) -> str:
    """
    LLM-as-judge: asks Groq whether the answer is grounded in the retrieved context.
    Returns 'faithful', 'partial', 'unfaithful', or 'unknown' on failure.
    """
    try:
        from src.config import get_groq_client, LLM_MODEL
        client = get_groq_client()
        prompt = (
            f"Context (retrieved book passages):\n{context}\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            "Does the answer stay within the provided context?\n"
            "Respond with ONLY one word: Faithful, Partial, or Unfaithful."
        )
        r = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.0,
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = r.choices[0].message.content.strip().lower()
        if "unfaithful" in raw:
            return "unfaithful"
        if "partial" in raw:
            return "partial"
        if "faithful" in raw:
            return "faithful"
        logger.warning(f"Unexpected faithfulness response: '{raw}'")
        return "unknown"
    except Exception as e:
        logger.warning(f"Faithfulness check failed: {e}")
        return "unknown"


def evaluate_response(
    question: str,
    answer: str,
    hits: List,
    context: str,
) -> dict:
    """
    Run all three evaluation metrics and return a results dict.

    Args:
        question: User's original question.
        answer:   Generated answer string.
        hits:     Qdrant ScoredPoint objects (provides similarity scores).
        context:  Formatted retrieved_docs string passed to the LLM.

    Returns:
        Dict with context_relevance (float), answer_relevance (float),
        faithfulness (str).
    """
    hit_scores = [float(h.score) for h in hits]
    result = {
        "context_relevance": compute_context_relevance(hit_scores),
        "answer_relevance":  compute_answer_relevance(question, answer),
        "faithfulness":      compute_faithfulness(question, answer, context),
    }
    logger.info(f"Eval metrics: {result}")
    return result
