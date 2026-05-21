"""
RAGAS-based batch evaluation for the RAG pipeline.

Uses RAGAS with:
  - LLM judge:   Groq llama-3.3-70b via LangChain wrapper
  - Embeddings:  Cohere embed-multilingual-v3.0 via LangChain wrapper
  - Metrics:     Faithfulness, AnswerRelevancy (ragas.metrics singletons)

Note: ragas.metrics singletons are deprecated in favour of ragas.metrics.collections
in RAGAS 0.4.x, but the collections API requires RAGAS's own llm_factory which is
incompatible with LangChain wrappers. We use the singleton API until RAGAS provides
a LangChain-compatible collections interface.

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

    This is a synchronous blocking function — call via asyncio.to_thread
    from async contexts so the FastAPI event loop is not blocked.

    Args:
        questions:      List of user questions.
        answers:        List of generated answers.
        contexts_list:  List of context lists (one list of strings per sample).

    Returns:
        Dict with keys:
          scores               — list of per-sample dicts
          avg_faithfulness     — float (0-1)
          avg_answer_relevancy — float (0-1)
          num_samples          — int
    """
    import warnings
    from ragas import evaluate
    from datasets import Dataset

    # Import old-API singleton — compatible with LangchainLLMWrapper.
    # AnswerRelevancy is excluded: it requests n=3 completions which Groq rejects (max n=1).
    # Answer relevance is already measured per-turn via the lightweight eval (src/evaluation.py).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import faithfulness

    logger.info(f"Starting RAGAS evaluation on {len(questions)} samples…")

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
        metrics=[faithfulness],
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
            }
        )

    faith_vals = [s["faithfulness"] for s in scores if s["faithfulness"] is not None]

    summary = {
        "scores": scores,
        "avg_faithfulness":     round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        "avg_answer_relevancy": None,  # measured per-turn via lightweight eval instead
        "num_samples": len(scores),
    }

    logger.info(f"RAGAS done — faithfulness={summary['avg_faithfulness']}")
    return summary


def _safe_float(val) -> Optional[float]:
    """Convert a value to float, returning None on failure."""
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None
