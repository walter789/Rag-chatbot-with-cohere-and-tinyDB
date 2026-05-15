"""
src/config.py
Central configuration management for RAG chatbot.
Handles environment variables, API client initialization, and constants.

This module ensures:
- No API keys hardcoded anywhere
- Single source of truth for configuration
- Easy to swap models/parameters
- Secure error messages (no key leakage)
"""

import os
from dotenv import load_dotenv
import cohere
from groq import Groq
from qdrant_client import QdrantClient

# Load environment variables from .env file
load_dotenv()


# ============================================
# API CLIENT INITIALIZATION (with error handling)
# ============================================

def get_cohere_client() -> cohere.ClientV2:
    """
    Initialize and return Cohere API client.
    
    Returns:
        cohere.ClientV2: Initialized Cohere client
    
    Raises:
        ValueError: If COHERE_API_KEY not found in .env
    """
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise ValueError(
            "❌ COHERE_API_KEY not found in .env file\n"
            "Get it from: https://dashboard.cohere.com/"
        )
    return cohere.ClientV2(api_key=api_key)


def get_groq_client() -> Groq:
    """
    Initialize and return Groq API client.
    
    Returns:
        Groq: Initialized Groq client
    
    Raises:
        ValueError: If GROQ_API_KEY not found in .env
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "❌ GROQ_API_KEY not found in .env file\n"
            "Get it from: https://console.groq.com/"
        )
    return Groq(api_key=api_key)


def get_qdrant_client() -> QdrantClient:
    """
    Initialize and return Qdrant vector database client.
    
    Returns:
        QdrantClient: Initialized Qdrant client
    
    Raises:
        ValueError: If QDRANT_URL or QDRANT_API_KEY not found in .env
    """
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    
    if not url or not api_key:
        raise ValueError(
            "❌ QDRANT_URL or QDRANT_API_KEY not found in .env file\n"
            "Get them from: https://cloud.qdrant.io/"
        )
    
    return QdrantClient(
        url=url,
        api_key=api_key,
        cloud_inference=True
    )


# ============================================
# CONFIGURATION CONSTANTS
# ============================================

# Vector Database Configuration
COLLECTION_NAME = "my_books"
VECTOR_DIMENSION = 1024  # Cohere embed-english-v3.0 produces 1024-dim vectors
SIMILARITY_METRIC = "cosine"  # Distance metric for vector comparison

# Embedding Model Configuration
EMBEDDING_MODEL = "embed-english-v3.0"
EMBEDDING_BATCH_SIZE = 100  # Process embeddings in batches for efficiency

# LLM Configuration
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.7  # Balanced between deterministic and creative
LLM_MAX_TOKENS = 500   # Maximum response length

# Search Configuration
SEARCH_LIMIT = 3  # Number of documents to retrieve by default
MIN_SIMILARITY_SCORE = 0.3  # Minimum score to consider a result relevant

# Memory Configuration
MEMORY_DB_PATH = "conversations.json"
MEMORY_RECENT_LIMIT = 5  # Number of recent conversations to include as context
MEMORY_MAX_TURNS = 1000  # Maximum conversations to store before archiving

# ============================================
# SYSTEM PROMPTS
# ============================================

SYSTEM_PROMPT = """You are a helpful book expert assistant.

Your responsibilities:
1. Answer questions using ONLY the provided books
2. Be honest if books don't contain the answer
3. Reference specific books and passages when possible
4. Keep responses concise and informative
5. If user references previous conversations, use that context but ground answers in provided books

Important: Do NOT make up information. Only use what's in the provided books."""

# ============================================
# ERROR MESSAGES
# ============================================

ERROR_MESSAGES = {
    "api_key_missing": "❌ API key not found. Check your .env file.",
    "no_api_key_cohere": "❌ COHERE_API_KEY missing. Get it from https://dashboard.cohere.com/",
    "no_api_key_groq": "❌ GROQ_API_KEY missing. Get it from https://console.groq.com/",
    "no_api_key_qdrant": "❌ QDRANT credentials missing. Get them from https://cloud.qdrant.io/",
    "no_results": "No relevant books found. Try a different search term.",
    "api_error": "Error communicating with API. Please check your connection and try again.",
    "empty_query": "Please enter a question.",
    "db_error": "Error accessing database. Please check permissions.",
    "embedding_error": "Error generating embeddings. Please try again.",
}

# ============================================
# LOGGING CONFIGURATION
# ============================================

LOG_FORMAT = "[%(levelname)s] %(asctime)s - %(name)s - %(message)s"
LOG_LEVEL = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL

# ============================================
# VALIDATION
# ============================================

def validate_config() -> bool:
    """
    Validate that all required environment variables are present.
    
    Returns:
        bool: True if all required variables present, False otherwise
    """
    required_vars = [
        "COHERE_API_KEY",
        "GROQ_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY"
    ]
    
    missing = [var for var in required_vars if not os.getenv(var)]
    
    if missing:
        print(f"❌ Missing environment variables: {', '.join(missing)}")
        print("Please copy .env.example to .env and fill in your API keys.")
        return False
    
    return True