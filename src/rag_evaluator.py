"""
src/rag_evaluator.py
RAGAS-based batch evaluation for the RAG pipeline.

Uses RAGAS (industry-standard RAG evaluation framework) with:
  - LLM judge:   Groq llama-3.3-70b via LangChain wrapper
  - Embeddings:  Cohere embed-multilingual-v3.0 via LangChain wrapper
  - Metrics:     Faithfulness, AnswerRelevancy

Run via POST /api/eval/batch — results available at GET /api/eval/status.
"""

import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)


def _build_llm():
    """Initialise Groq LLM wrapped for RAGAS."""
    from langchain_groq import ChatGroq
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(
        ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.0,
        )
    )


def _build_embeddings():
    """Initialise Cohere embeddings wrapped for RAGAS."""
    from langchain_cohere import CohereEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(
        CohereEmbeddings(
            model="embed-multilingual-v3.0",
            cohere_api_key=os.getenv("COHERE_API_KEY"),
        )
    )


def run_ragas_evaluation(
    questions: List[str],
    answers: List[str],
    contexts_list: List[List[str]],
) -> dict:
    """
    Run RAGAS evaluation on a batch of question/answer/context triples.

    Args:
        questions:      List of user questions.
        answers:        List of generated answers.
        contexts_list:  List of context lists (one list of strings per sample).

    Returns:
        Dict with keys:
          scores         — list of per-sample dicts (faithfulness, answer_relevancy)
          avg_faithfulness     — float (0-1)
          avg_answer_relevancy — float (0-1)
          num_samples    — int
    """
    from ragas import evaluate
    from ragas.metrics.collections import faithfulness, answer_relevancy
    from datasets import Dataset

    logger.info(f"Starting RAGAS evaluation on {len(questions)} samples…")

    # RAGAS 0.4.x column names: user_input / response / retrieved_contexts
    dataset = Dataset.from_dict(
        {
            "user_input": questions,
            "response": answers,
            "retrieved_contexts": contexts_list,
        }
    )

    llm = _build_llm()
    embeddings = _build_embeddings()

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    df = result.to_pandas()

    scores = []
    for _, row in df.iterrows():
        scores.append(
            {
                "question": row.get("user_input", ""),
                "faithfulness": _safe_float(row.get("faithfulness")),
                "answer_relevancy": _safe_float(row.get("answer_relevancy")),
            }
        )

    faith_vals = [s["faithfulness"] for s in scores if s["faithfulness"] is not None]
    rel_vals   = [s["answer_relevancy"] for s in scores if s["answer_relevancy"] is not None]

    summary = {
        "scores": scores,
        "avg_faithfulness":     round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        "avg_answer_relevancy": round(sum(rel_vals) / len(rel_vals), 4)     if rel_vals   else None,
        "num_samples": len(scores),
    }

    logger.info(
        f"RAGAS done — faithfulness={summary['avg_faithfulness']}, "
        f"answer_relevancy={summary['avg_answer_relevancy']}"
    )
    return summary


def _safe_float(val) -> Optional[float]:
    """Convert a value to float, returning None on failure."""
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None
