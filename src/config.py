"""
Central configuration management for RAG chatbot.
Handles environment variables, API client initialization, and constants.

"""

import os
from dotenv import load_dotenv
import cohere
from groq import Groq
from qdrant_client import QdrantClient

# Load environment variables from .env file
load_dotenv()


# ===================
# API CLIENT INITIALIZATION
# ===================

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


# ===================
# CONFIGURATION CONSTANTS
# ===================

# Vector Database Configuration
COLLECTION_NAME = "my_books"

# Cohere embed-english-v3.0 produces 1024-dim vectors
VECTOR_DIMENSION = 1024

# Distance metric for vector comparison
SIMILARITY_METRIC = "cosine"

# Embedding Model Configuration
EMBEDDING_MODEL = "embed-multilingual-v3.0"

# ISO 639-1 display names surfaced in the frontend language badge
SUPPORTED_LANGUAGES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish",
    "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
    "ar": "Arabic", "tr": "Turkish", "sv": "Swedish",
}

# Process embeddings in batches for efficiency
EMBEDDING_BATCH_SIZE = 96  # Cohere trial key hard limit is 96 texts per call

# LLM Configuration
LLM_MODEL = "llama-3.3-70b-versatile"

# Balanced between deterministic and creative
LLM_TEMPERATURE = 0.7

# Maximum response length
LLM_MAX_TOKENS = 500

# Search Configuration
# Number of candidate documents fetched from Qdrant before reranking
RETRIEVAL_LIMIT = 10

# Final number of documents passed to the LLM after reranking
SEARCH_LIMIT = 3

# Minimum score to consider a result relevant
MIN_SIMILARITY_SCORE = 0.45

# Cohere cross-encoder reranker model (multilingual, same key as embeddings)
RERANK_MODEL = "rerank-multilingual-v3.0"

# Memory Configuration
MEMORY_DB_PATH = "conversations.json"

# Number of recent conversations to include as context
MEMORY_RECENT_LIMIT = 5

# Maximum conversations to store before archiving
MEMORY_MAX_TURNS = 1000 


# ==================
# SYSTEM PROMPTS
# ==================

SYSTEM_PROMPT = """You are a helpful book expert assistant.

Your responsibilities:
1. Answer questions using ONLY the provided books
2. Be honest if books don't contain the answer
3. Reference specific books and passages when possible
4. Keep responses concise and informative
5. If user references previous conversations, use that context but ground answers in provided books

Important: Do NOT make up information. Only use what's in the provided books."""


# ===================
# ERROR MESSAGES
# ===================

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

# ===================
# LOGGING CONFIGURATION
# ===================

LOG_FORMAT = "[%(levelname)s] %(asctime)s - %(name)s - %(message)s"

# Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL = "INFO"  

# ==================
# VALIDATION
# ==================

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