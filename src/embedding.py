"""
Handles text-to-vector embedding generation using Cohere API.

This module converts text into 1024-dimensional embeddings for semantic search.
It handles both document embeddings and query embeddings with appropriate context.
"""

import logging
import time
from typing import List

from src.config import get_cohere_client, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE

logger = logging.getLogger(__name__)


def get_cohere_embeddings(
    texts: List[str],
    input_type: str = "search_document"
) -> List[List[float]]:
    """
    Convert text to Cohere embeddings.
    
    Args:
        texts: List of text strings to embed
        input_type: "search_document" for documents, "search_query" for queries
    
    Returns:
        List of embeddings (each is a list of 1024 floats)
    
    Raises:
        ValueError: If API key is missing
        Exception: If embedding generation fails
    
    Example:
        >>> embeddings = get_cohere_embeddings(["Hello world"], "search_query")
        >>> len(embeddings[0])  # 1024
    """
    try:
        if not texts:
            raise ValueError("texts list cannot be empty")
        
        if input_type not in ["search_document", "search_query"]:
            raise ValueError(f"input_type must be 'search_document' or 'search_query', got {input_type}")
        
        logger.info(f"Generating embeddings for {len(texts)} texts (type: {input_type})")

        co = get_cohere_client()
        # Cohere trial key: max 96 texts per call — batch and concatenate
        batch_size = min(EMBEDDING_BATCH_SIZE, 96)
        all_embeddings: List[List[float]] = []
        total_batches = -(-len(texts) // batch_size)

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            logger.info(f"  Embedding batch {batch_num}/{total_batches} ({len(batch)} texts)")

            # Retry up to 3 times on rate limit (429) with exponential back-off
            for attempt in range(3):
                try:
                    response = co.embed(
                        texts=batch,
                        model=EMBEDDING_MODEL,
                        input_type=input_type,
                    )
                    all_embeddings.extend(response.embeddings.float_)
                    break
                except Exception as e:
                    if "429" in str(e) and attempt < 2:
                        wait = 60 * (attempt + 1)  # 60s, then 120s
                        logger.warning(f"Rate limited — waiting {wait}s before retry {attempt + 2}/3")
                        time.sleep(wait)
                    else:
                        raise

            # Small delay between batches to stay within token/minute budget
            if batch_num < total_batches:
                time.sleep(1)

        logger.info(f"✓ Generated {len(all_embeddings)} embeddings")
        return all_embeddings
        
    except ValueError as e:
        logger.error(f"Validation error in embedding: {str(e)}")
        raise ValueError(f"Embedding validation failed: {str(e)}")
    except Exception as e:
        logger.error(f"Cohere API error: {str(e)}")
        raise Exception(f"Embedding generation failed: {str(e)}")


def embed_documents(documents: List[dict]) -> List[List[float]]:
    """
    Embed all document descriptions for storage in vector database.
    
    This function extracts descriptions from documents and generates
    embeddings optimized for document storage and retrieval.
    
    Args:
        documents: List of document dictionaries with "description" key
    
    Returns:
        List of embeddings for each document
    
    Raises:
        ValueError: If documents list is empty or missing description key
        Exception: If embedding generation fails
    
    Example:
        >>> docs = [{"description": "A book about aliens"}]
        >>> embeddings = embed_documents(docs)
    """
    try:
        if not documents:
            raise ValueError("documents list cannot be empty")
        
        if not all("description" in doc for doc in documents):
            raise ValueError("All documents must have 'description' key")
        
        descriptions = [doc["description"] for doc in documents]
        logger.info(f"Embedding {len(documents)} documents")
        
        return get_cohere_embeddings(descriptions, input_type="search_document")
        
    except ValueError as e:
        logger.error(f"Document embedding validation error: {str(e)}")
        raise ValueError(f"Document embedding failed: {str(e)}")
    except Exception as e:
        logger.error(f"Document embedding error: {str(e)}")
        raise Exception(f"Document embedding failed: {str(e)}")


def embed_query(query: str) -> List[float]:
    """
    Embed a user query for semantic search.
    
    This function generates an embedding optimized for query matching,
    which may differ slightly from document embeddings for better retrieval.
    
    Args:
        query: User's question or search term
    
    Returns:
        Single embedding vector (list of 1024 floats)
    
    Raises:
        ValueError: If query is empty
        Exception: If embedding generation fails
    
    Example:
        >>> embedding = embed_query("What is an alien invasion?")
        >>> len(embedding)  # 1024
    """
    try:
        if not query or not query.strip():
            raise ValueError("query cannot be empty")
        
        logger.info(f"Embedding query: {query[:50]}...")
        embeddings = get_cohere_embeddings([query], input_type="search_query")
        
        # Extract first (and only) embedding
        return embeddings[0] 
        
    except ValueError as e:
        logger.error(f"Query embedding validation error: {str(e)}")
        raise ValueError(f"Query embedding failed: {str(e)}")
    except Exception as e:
        logger.error(f"Query embedding error: {str(e)}")
        raise Exception(f"Query embedding failed: {str(e)}")