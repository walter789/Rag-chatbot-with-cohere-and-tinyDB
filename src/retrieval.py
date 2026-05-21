"""
Handles vector database operations using Qdrant.
Stores and searches document embeddings.

This module handles:
- Setting up the vector database
- Uploading document embeddings
- Searching for relevant documents via semantic similarity
"""

import logging
from typing import List

from qdrant_client import models

from src.config import (
    get_qdrant_client,
    get_cohere_client,
    COLLECTION_NAME,
    VECTOR_DIMENSION,
    SIMILARITY_METRIC,
    SEARCH_LIMIT,
    RETRIEVAL_LIMIT,
    MIN_SIMILARITY_SCORE,
    RERANK_MODEL,
)
from src.embedding import embed_documents, embed_query

logger = logging.getLogger(__name__)


def setup_vector_database(documents: List[dict]) -> None:
    """
    One-time setup: create collection and upload document embeddings.
    
    This function:
    1. Deletes existing collection (if any)
    2. Creates new collection with correct vector dimension
    3. Embeds all documents using Cohere
    4. Uploads to Qdrant
    
    Call this once at application startup.
    
    Args:
        documents: List of document dictionaries with 'description' key
    
    Raises:
        Exception: If setup fails
    
    Example:
        >>> from data import documents
        >>> setup_vector_database(documents)
        ✓ Created collection...
    """
    try:
        logger.info("Starting vector database setup")
        client = get_qdrant_client()

        # Skip re-indexing if collection already has the correct number of points.
        # This avoids redundant Cohere API calls (and rate-limit errors) on every restart.
        try:
            info = client.get_collection(collection_name=COLLECTION_NAME)
            existing = info.points_count
            if existing == len(documents):
                logger.info(
                    f"Collection '{COLLECTION_NAME}' already has {existing} points — skipping re-indexing"
                )
                print(f"✓ Collection up-to-date ({existing} books) — skipping re-indexing\n")
                return
            logger.info(
                f"Collection has {existing} points but corpus has {len(documents)} — re-indexing"
            )
        except Exception:
            logger.info(f"Collection '{COLLECTION_NAME}' not found — creating fresh")

        # Delete stale collection if it exists
        try:
            client.delete_collection(collection_name=COLLECTION_NAME)
            logger.info(f"✓ Deleted existing collection '{COLLECTION_NAME}'")
            print(f"✓ Deleted existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass

        # Create new collection with Cohere's vector dimension
        logger.info(f"Creating collection '{COLLECTION_NAME}' with {VECTOR_DIMENSION}D vectors")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_DIMENSION,
                distance=models.Distance.COSINE if SIMILARITY_METRIC == "cosine" else models.Distance.EUCLIDEAN
            )
        )
        print(f"✓ Created collection with vector size {VECTOR_DIMENSION}")
        logger.info(f"✓ Created collection '{COLLECTION_NAME}'")

        # Embed all documents
        print("📚 Embedding documents...")
        logger.info(f"Embedding {len(documents)} documents")
        embeddings = embed_documents(documents)

        # Upload to Qdrant
        print("⬆️  Uploading to Qdrant...")
        logger.info(f"Uploading {len(documents)} documents to Qdrant")
        client.upload_points(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=idx,
                    vector=embeddings[idx],
                    payload=doc
                )
                for idx, doc in enumerate(documents)
            ],
        )

        print(f"✓ Uploaded {len(documents)} documents\n")
        logger.info(f"✓ Successfully uploaded {len(documents)} documents to Qdrant")
        
    except Exception as e:
        logger.error(f"Vector database setup failed: {str(e)}")
        raise Exception(f"Vector database setup failed: {str(e)}")


def search_documents(query: str, limit: int = SEARCH_LIMIT) -> List:
    """
    Search for documents relevant to the query using semantic similarity.
    
    This function:
    1. Embeds the query using Cohere
    2. Searches Qdrant for similar documents
    3. Returns results ranked by similarity
    
    Args:
        query: User's question or search term
        limit: Maximum number of results to return (default: 3)
    
    Returns:
        List of ScoredPoint objects with payload and similarity score
        Each point contains:
        - id: Document ID
        - score: Similarity score (0-1, higher is better)
        - payload: Document data (name, description, author, year, etc.)
    
    Raises:
        ValueError: If query is empty
        Exception: If search fails
    
    Example:
        >>> hits = search_documents("alien invasion")
        >>> len(hits)  # 3
        >>> hits[0].payload['name']
        'The War of the Worlds'
    """
    try:
        if not query or not query.strip():
            raise ValueError("query cannot be empty")
        
        if limit < 1:
            raise ValueError("limit must be >= 1")
        
        logger.info(f"Searching for: '{query}' (limit: {limit})")
        client = get_qdrant_client()
        
        # Embed the query
        logger.debug("Embedding query...")
        query_vector = embed_query(query)
        
        # Search Qdrant
        logger.debug(f"Querying Qdrant with vector of dimension {len(query_vector)}")
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=limit,
        )
        
        hits = results.points
        logger.info(f"✓ Found {len(hits)} results")
        
        # Filter by minimum similarity score
        filtered_hits = [h for h in hits if h.score >= MIN_SIMILARITY_SCORE]
        if len(filtered_hits) < len(hits):
            logger.info(f"Filtered to {len(filtered_hits)} results above similarity threshold {MIN_SIMILARITY_SCORE}")
        
        return filtered_hits
        
    except ValueError as e:
        logger.error(f"Search validation error: {str(e)}")
        raise ValueError(f"Search failed: {str(e)}")
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise Exception(f"Search failed: {str(e)}")


def rerank_documents(query: str, hits: List, top_n: int = SEARCH_LIMIT) -> List:
    """
    Rerank Qdrant hits using Cohere cross-encoder.

    Fetches top_n best results from hits according to a dedicated reranker
    model that scores each document against the query directly (cross-encoder),
    rather than relying solely on vector cosine similarity.

    Falls back to original order (truncated) on any error so the pipeline
    never breaks due to a reranking failure.
    """
    if not hits or len(hits) <= top_n:
        return hits

    try:
        co = get_cohere_client()
        docs = [h.payload.get("description", "") for h in hits]
        response = co.rerank(
            model=RERANK_MODEL,
            query=query,
            documents=docs,
            top_n=top_n,
        )
        reranked = [hits[r.index] for r in response.results]
        logger.info(f"Reranked {len(hits)} → {len(reranked)} documents")
        return reranked
    except Exception as e:
        logger.warning(f"Reranking failed, falling back to top-{top_n} by vector score: {e}")
        return hits[:top_n]


def search_and_rerank(query: str, final_limit: int = SEARCH_LIMIT) -> List:
    """
    Full retrieval pipeline: fetch RETRIEVAL_LIMIT candidates from Qdrant,
    then rerank to final_limit using Cohere cross-encoder.
    """
    candidates = search_documents(query, limit=RETRIEVAL_LIMIT)
    return rerank_documents(query, candidates, top_n=final_limit)


def ingest_book(document: dict) -> int:
    """
    Embed and upsert a single book into Qdrant without a server restart.

    Args:
        document: Dict with keys name, author, year, description.

    Returns:
        Assigned Qdrant point ID.
    """
    from src.embedding import get_cohere_embeddings

    client = get_qdrant_client()
    doc_id = client.count(collection_name=COLLECTION_NAME).count

    embedding = get_cohere_embeddings(
        [document["description"]], input_type="search_document"
    )[0]

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[models.PointStruct(id=doc_id, vector=embedding, payload=document)],
    )
    logger.info(f"Ingested '{document.get('name')}' with ID {doc_id}")
    return doc_id


def get_document_by_id(doc_id: int) -> dict:
    """
    Retrieve a single document by its ID.
    
    Args:
        doc_id: Document ID
    
    Returns:
        Document payload
    
    Raises:
        Exception: If document not found or retrieval fails
    """
    try:
        logger.info(f"Retrieving document with ID {doc_id}")
        client = get_qdrant_client()
        
        point = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[doc_id]
        )
        
        if not point:
            raise Exception(f"Document with ID {doc_id} not found")
        
        return point[0].payload
        
    except Exception as e:
        logger.error(f"Document retrieval error: {str(e)}")
        raise Exception(f"Could not retrieve document: {str(e)}")