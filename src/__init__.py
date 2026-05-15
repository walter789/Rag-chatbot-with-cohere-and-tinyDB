"""
src package

RAG Chatbot core modules for production-ready Retrieval-Augmented Generation.

Modules:
    config: API configuration and client initialization
    embedding: Cohere embedding generation
    retrieval: Qdrant vector database operations
    generation: Groq LLM answer generation
    memory: Conversation history management with TinyDB
    rag_pipeline: Complete RAG orchestration

Example:
    >>> from src.rag_pipeline import RAGPipeline
    >>> rag = RAGPipeline(use_memory=True)
    >>> result = rag.process("What is AI?")
    >>> print(result['answer'])

Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "AI Engineer"
__description__ = "Production-ready RAG Chatbot with Conversation Memory"

# Make key classes available at package level
from src.rag_pipeline import RAGPipeline
from src.memory import ConversationMemory
from src.config import get_cohere_client, get_groq_client, get_qdrant_client

__all__ = [
    "RAGPipeline",
    "ConversationMemory",
    "get_cohere_client",
    "get_groq_client",
    "get_qdrant_client",
]