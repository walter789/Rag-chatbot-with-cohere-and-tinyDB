"""
main.py
Entry point for RAG Chatbot with Conversation Memory.

This is the main application file. Run this to start the interactive chatbot:
    python main.py

The chatbot will:
1. Validate configuration (check API keys exist)
2. Set up vector database (first run only)
3. Initialize RAG pipeline with memory
4. Enter interactive mode for Q&A
"""

import sys
import logging

from data import documents
from src.config import validate_config
from src.retrieval import setup_vector_database
from src.rag_pipeline import RAGPipeline

# ============================================
# LOGGING SETUP
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)

logger = logging.getLogger(__name__)


# ============================================
# HELPER FUNCTIONS
# ============================================

def display_welcome():
    """Display welcome message and system info."""
    print("=" * 60)
    print("📚 BOOK EXPERT RAG CHATBOT WITH MEMORY")
    print("=" * 60)
    print("Powered by:")
    print("  • Cohere for embeddings (semantic search)")
    print("  • Qdrant for vector database")
    print("  • Groq for fast LLM inference")
    print("  • TinyDB for conversation memory")
    print("\n" + "=" * 60)


def display_commands():
    """Display available commands."""
    print("\n📖 COMMANDS:")
    print("  quit, exit, q     - Exit the chatbot")
    print("  memory stats      - Show conversation statistics")
    print("  clear memory      - Clear conversation history")
    print("  search [keyword]  - Search past conversations")
    print("  help              - Show this help message")
    print("=" * 60 + "\n")


def handle_memory_stats(rag: RAGPipeline) -> None:
    """Handle 'memory stats' command."""
    stats = rag.get_memory_stats()
    
    if "error" in stats:
        print(f"❌ {stats['error']}\n")
    else:
        print(f"\n📊 Memory Statistics:")
        print(f"   Total conversations: {stats['total_turns']}")
        print(f"   First conversation: {stats['first_turn']}")
        print(f"   Last conversation: {stats['last_turn']}")
        print(f"   Database file: {stats['memory_file']}\n")


def handle_clear_memory(rag: RAGPipeline) -> None:
    """Handle 'clear memory' command with confirmation."""
    try:
        confirm = input(
            "⚠️  Are you sure? This will delete all conversation history. (yes/no): "
        ).strip().lower()
        
        if confirm == 'yes':
            rag.clear_memory()
        else:
            print("Cancelled.\n")
    except Exception as e:
        print(f"❌ Error: {str(e)}\n")
        logger.error(f"Error clearing memory: {str(e)}")


def handle_search_memory(rag: RAGPipeline, keyword: str) -> None:
    """Handle 'search [keyword]' command."""
    if not keyword:
        print("Please provide a search term.\n")
        return
    
    try:
        results = rag.search_memory(keyword)
        
        if results:
            print(f"\n🔎 Found {len(results)} conversation(s) with '{keyword}':\n")
            for i, turn in enumerate(results, 1):
                print(f"{i}. Q: {turn['question']}")
                answer_preview = (
                    turn['answer'][:100] + "..." 
                    if len(turn['answer']) > 100 
                    else turn['answer']
                )
                print(f"   A: {answer_preview}\n")
        else:
            print(f"No conversations found with '{keyword}'\n")
            logger.info(f"No results for search: {keyword}")
    except Exception as e:
        print(f"❌ Error: {str(e)}\n")
        logger.error(f"Error searching memory: {str(e)}")


# ============================================
# MAIN APPLICATION
# ============================================

def main():
    """Main application loop - interactive chatbot."""
    
    # Display welcome message
    display_welcome()
    logger.info("=" * 60)
    logger.info("RAG Chatbot started")
    logger.info("=" * 60)
    
    # Validate configuration
    logger.info("Validating configuration...")
    if not validate_config():
        logger.error("Configuration validation failed")
        print("\n❌ Configuration validation failed")
        print("Please check your .env file and ensure all API keys are present.")
        print("\nTo fix this:")
        print("1. Copy .env.example to .env")
        print("2. Fill in your API keys:")
        print("   - COHERE_API_KEY from https://dashboard.cohere.com/")
        print("   - GROQ_API_KEY from https://console.groq.com/")
        print("   - QDRANT_URL and QDRANT_API_KEY from https://cloud.qdrant.io/")
        sys.exit(1)
    
    print("✓ Configuration validated\n")
    logger.info("Configuration validated")
    
    # One-time setup: create vector database
    try:
        logger.info("Setting up vector database...")
        print("Setting up vector database...")
        setup_vector_database(documents)
        print()
        logger.info("Vector database setup complete")
    except Exception as e:
        logger.error(f"Setup failed: {str(e)}")
        print(f"\n❌ Setup failed: {e}")
        print("\nPlease check:")
        print("1. Your .env file has correct API keys")
        print("2. You have internet connection")
        print("3. API services are accessible")
        sys.exit(1)
    
    # Initialize RAG pipeline with memory
    try:
        logger.info("Initializing RAG pipeline...")
        rag = RAGPipeline(
            memory_db_path="conversations.json",
            use_memory=True  # Enable conversation memory
        )
        logger.info("RAG pipeline initialized")
    except Exception as e:
        logger.error(f"Pipeline initialization failed: {str(e)}")
        print(f"\n❌ Failed to initialize pipeline: {e}")
        print("Please check your configuration and try again.")
        sys.exit(1)
    
    # Interactive chatbot loop
    print("=" * 60)
    print("Ask questions about books! Your conversations are saved.")
    print("Type 'help' for commands.\n")
    
    display_commands()
    
    logger.info("Entering interactive mode")
    
    while True:
        try:
            # Get user input
            user_input = input("📖 You: ").strip()
            
            # Handle empty input
            if not user_input:
                print("Please enter a question.\n")
                continue
            
            # Handle exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Your conversations have been saved.")
                logger.info("User exited chatbot normally")
                break
            
            # Handle help command
            if user_input.lower() == 'help':
                display_commands()
                continue
            
            # Handle memory commands
            if user_input.lower() == 'memory stats':
                handle_memory_stats(rag)
                continue
            
            if user_input.lower() == 'clear memory':
                handle_clear_memory(rag)
                continue
            
            if user_input.lower().startswith('search '):
                keyword = user_input[7:].strip()
                handle_search_memory(rag, keyword)
                continue
            
            # Run RAG pipeline for regular questions
            try:
                logger.info(f"Processing question: {user_input[:50]}...")
                result = rag.process(user_input, search_limit=3)
                
                # Display answer
                print(f"🤖 Assistant: {result['answer']}\n")
                logger.info("Answer generated successfully")
                
            except ValueError as e:
                print(f"❌ Input error: {e}\n")
                logger.warning(f"Input validation error: {e}")
            except Exception as e:
                print(f"❌ Error: {e}")
                print("Please try again.\n")
                logger.error(f"Processing error: {e}")
        
        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print("\n\n👋 Goodbye!")
            logger.info("User interrupted chatbot with Ctrl+C")
            break
        except Exception as e:
            # Catch any unexpected errors
            print(f"❌ Unexpected error: {e}\n")
            logger.error(f"Unexpected error in main loop: {e}")
            continue


# ============================================
# ENTRY POINT
# ============================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        logger.info("Application terminated by user")
        sys.exit(0)
    except Exception as e:
        logger.critical(f"Critical error: {str(e)}")
        print(f"\n❌ Critical error: {e}")
        print("Please report this issue with the error message above.")
        sys.exit(1)