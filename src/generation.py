"""
Handles LLM text generation using Groq API.

This module:
- Formats retrieved documents for LLM context
- Calls Groq API with proper prompts
- Integrates conversation memory for context-aware responses
"""

import logging
from typing import List, Optional

from src.config import (
    get_groq_client,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    SYSTEM_PROMPT
)
from src.language import get_language_name

logger = logging.getLogger(__name__)


def format_documents(hits: List) -> str:
    """
    Format retrieved documents into readable context for the LLM.
    
    Transforms ScoredPoint objects into a formatted string that can be
    included in the LLM prompt.
    
    Args:
        hits: List of ScoredPoint objects from Qdrant search
    
    Returns:
        Formatted string with book information
        Format: "- Title (Year): Description\n- Title2..."
    
    Example:
        >>> hits = [ScoredPoint(...), ScoredPoint(...)]
        >>> formatted = format_documents(hits)
        >>> print(formatted)
        - Book Title (1999): Book description here
        - Another Book (2020): Another description
    """
    try:
        if not hits:
            logger.warning("format_documents called with empty hits list")
            return "No documents provided."
        
        formatted_docs = []
        for hit in hits:
            payload = hit.payload
            line = f"- {payload['name']} ({payload['year']}): {payload['description']}"
            formatted_docs.append(line)
        
        result = "\n".join(formatted_docs)
        logger.debug(f"Formatted {len(hits)} documents for LLM context")
        
        return result
        
    except KeyError as e:
        logger.error(f"Missing expected field in document payload: {str(e)}")
        raise Exception(f"Document format error: document missing '{e}' field")
    except Exception as e:
        logger.error(f"Document formatting error: {str(e)}")
        raise Exception(f"Could not format documents: {str(e)}")


def _build_messages(
    user_question: str,
    retrieved_docs: str,
    conversation_context: Optional[str],
    language: str
) -> list:
    """Build the messages list shared by both blocking and streaming generation."""
    language_instruction = ""
    if language and language != "en":
        lang_name = get_language_name(language)
        language_instruction = (
            f"\n\nIMPORTANT: The user asked in {lang_name}. "
            f"Respond in {lang_name}. Do NOT respond in English."
        )

    context_section = ""
    if conversation_context and conversation_context.strip():
        context_section = f"""
Previous conversations for reference:
{conversation_context}

"""

    user_message = f"""Books in our database:
{retrieved_docs}

{context_section}User question: {user_question}

Please answer based ONLY on the books provided.
You can reference previous conversations if relevant, but always ground your answer in the provided books.
If the books don't contain information to fully answer the question, be honest about that."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT + language_instruction},
        {"role": "user", "content": user_message},
    ]


def generate_answer(
    user_question: str,
    retrieved_docs: str,
    conversation_context: Optional[str] = None,
    language: str = "en"
) -> str:
    """
    Generate an answer using Groq LLM with context.
    
    Calls Groq API with:
    - System prompt (defines assistant behavior)
    - Retrieved documents (grounding for answer)
    - User question (what they're asking)
    - Conversation history (optional, for context-awareness)
    
    Args:
        user_question: The user's question
        retrieved_docs: Formatted retrieved documents from Qdrant
        conversation_context: Optional previous conversation history
    
    Returns:
        Generated answer from the LLM
    
    Raises:
        ValueError: If question or documents are invalid
        Exception: If API call fails
    
    Example:
        >>> answer = generate_answer(
        ...     "What is X?",
        ...     "- Book 1: Description\n- Book 2: Description"
        ... )
        >>> print(answer)
        "Based on the provided books..."
    """
    try:
        # Validate inputs
        if not user_question or not user_question.strip():
            raise ValueError("user_question cannot be empty")
        
        if not retrieved_docs or not retrieved_docs.strip():
            raise ValueError("retrieved_docs cannot be empty")
        
        logger.info(f"Generating answer for: '{user_question[:50]}...' [lang={language}]")
        groq_client = get_groq_client()
        messages = _build_messages(user_question, retrieved_docs, conversation_context, language)
        logger.debug(f"Calling Groq API with model {LLM_MODEL}")
        response = groq_client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            messages=messages,
        )
        
        answer = response.choices[0].message.content
        logger.info(f"✓ Generated answer ({len(answer)} chars)")
        
        return answer
        
    except ValueError as e:
        logger.error(f"Validation error in answer generation: {str(e)}")
        raise ValueError(f"Answer generation validation failed: {str(e)}")
    except Exception as e:
        logger.error(f"Groq API error: {str(e)}")
        raise Exception(f"Answer generation failed: {str(e)}")


def generate_answer_stream(
    user_question: str,
    retrieved_docs: str,
    conversation_context: Optional[str] = None,
    language: str = "en"
):
    """
    Yield answer tokens from Groq using real server-sent streaming (stream=True).

    Each yield is a single token string as it arrives from the API,
    so the caller sees words appear progressively rather than waiting
    for the full response.

    Args:
        user_question: The user's question.
        retrieved_docs: Formatted retrieved documents from Qdrant.
        conversation_context: Optional previous conversation history.
        language: ISO 639-1 language code detected from the query.

    Yields:
        str: Individual token strings as they stream from Groq.

    Raises:
        ValueError: If question or documents are invalid.
        Exception: If the Groq API call fails.
    """
    try:
        if not user_question or not user_question.strip():
            raise ValueError("user_question cannot be empty")
        if not retrieved_docs or not retrieved_docs.strip():
            raise ValueError("retrieved_docs cannot be empty")

        logger.info(f"Streaming answer for: '{user_question[:50]}...' [lang={language}]")
        groq_client = get_groq_client()
        messages = _build_messages(user_question, retrieved_docs, conversation_context, language)

        stream = groq_client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            stream=True,
            messages=messages,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token

        logger.info("Groq stream finished")

    except ValueError as e:
        logger.error(f"Validation error in stream generation: {str(e)}")
        raise ValueError(f"Stream generation validation failed: {str(e)}")
    except Exception as e:
        logger.error(f"Groq streaming error: {str(e)}")
        raise Exception(f"Stream generation failed: {str(e)}")