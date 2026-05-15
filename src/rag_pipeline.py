"""
src/rag_pipeline.py
Orchestrates the complete RAG pipeline: retrieval + augmentation + generation.

This module combines all components into a cohesive RAG system:
1. Search documents (retrieval)
2. Format context (augmentation)
3. Include memory
4. Generate answer (generation)
5. Save to memory
"""

import logging
from typing import Dict, List, Optional

from src.retrieval import search_documents
from src.generation import format_documents, generate_answer
from src.memory import ConversationMemory

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Main RAG (Retrieval-Augmented Generation) pipeline orchestrator.
    
    Combines semantic search, context formatting, and LLM generation
    with conversation memory for multi-turn awareness.
    
    Example:
        >>> pipeline = RAGPipeline(use_memory=True)
        >>> result = pipeline.process("What is AI?")
        >>> print(result['answer'])
        'Based on the provided books...'
    """
    
    def __init__(self, memory_db_path: str = "conversations.json", use_memory: bool = True):
        """
        Initialize RAG pipeline.
        
        Args:
            memory_db_path: Path to conversation database
            use_memory: Whether to use conversation memory (default: True)
        
        Raises:
            Exception: If memory initialization fails
        """
        try:
            self.use_memory = use_memory
            self.memory = None
            
            if use_memory:
                self.memory = ConversationMemory(memory_db_path)
                logger.info("✓ Initialized RAG pipeline with memory")
            else:
                logger.info("✓ Initialized RAG pipeline without memory")
                
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
            raise Exception(f"RAG pipeline initialization failed: {str(e)}")
    
    def process(self, user_question: str, search_limit: int = 3) -> Dict:
        """
        Process user question through complete RAG pipeline.
        
        Pipeline steps:
        1. Retrieve: Search for relevant documents using semantic similarity
        2. Augment: Format documents and include conversation context
        3. Generate: Call LLM to generate answer with all context
        4. Remember: Save Q&A to memory
        
        Args:
            user_question: User's question about the books
            search_limit: Number of documents to retrieve (default: 3)
        
        Returns:
            Dictionary with:
            - "question": Original question
            - "retrieved_books": List of book titles
            - "answer": Generated answer
            - "search_scores": Similarity scores for retrieved books
        
        Raises:
            ValueError: If question is empty
            Exception: If any pipeline step fails
        
        Example:
            >>> result = pipeline.process("What happens in alien books?")
            >>> print(result['answer'])
            >>> result['retrieved_books']
            ['The War of the Worlds', 'Andromeda Strain', ...]
        """
        try:
            # Step 0: Validate input
            if not user_question or not user_question.strip():
                raise ValueError("Question cannot be empty")
            
            user_question = user_question.strip()
            logger.info(f"Processing question: '{user_question}'")
            
            # Step 1: RETRIEVAL - Search for relevant documents
            logger.debug("Step 1: Retrieving relevant documents...")
            print(f"\n🔍 Your question: '{user_question}'")
            print("⏳ Processing...\n   Searching for relevant books...")
            
            hits = search_documents(user_question, limit=search_limit)
            
            if not hits:
                logger.warning("No relevant documents found")
                raise Exception("No relevant books found. Try a different search term.")
            
            # Extract book info and scores
            retrieved_books = []
            search_scores = []
            
            print(f"   ✓ Found {len(hits)} relevant books:")
            for hit in hits:
                title = hit.payload['name']
                score = hit.score
                retrieved_books.append(title)
                search_scores.append(score)
                print(f"     - {title} (similarity: {score:.3f})")
            
            logger.info(f"✓ Retrieved {len(hits)} documents")
            
            # Step 2: AUGMENTATION - Format documents and get context
            logger.debug("Step 2: Formatting documents and gathering context...")
            print("   Formatting documents...")
            
            retrieved_docs = format_documents(hits)
            
            # Get conversation context if memory is enabled
            conversation_context = None
            if self.use_memory and self.memory:
                logger.debug("Loading conversation history...")
                recent_turns = self.memory.get_recent_turns(limit=5)
                conversation_context = self.memory.format_for_context(recent_turns)
            
            # Step 3: GENERATION - Generate answer with LLM
            logger.debug("Step 3: Generating answer with LLM...")
            print("   ✓ Generating answer with Groq LLM...\n")
            
            answer = generate_answer(user_question, retrieved_docs, conversation_context)
            
            # Step 4: REMEMBER - Save to memory if enabled
            if self.use_memory and self.memory:
                logger.debug("Saving conversation to memory...")
                self.memory.save_turn(user_question, answer)
            
            logger.info("✓ RAG pipeline completed successfully")
            
            return {
                "question": user_question,
                "retrieved_books": retrieved_books,
                "search_scores": search_scores,
                "answer": answer
            }
            
        except ValueError as e:
            logger.error(f"Validation error: {str(e)}")
            raise ValueError(str(e))
        except Exception as e:
            logger.error(f"RAG pipeline error: {str(e)}")
            raise Exception(f"RAG pipeline failed: {str(e)}")
    
    # ============================================
    # Memory Management Methods
    # ============================================
    
    def get_memory_stats(self) -> Dict:
        """
        Get conversation memory statistics.
        
        Returns:
            Dictionary with memory stats or error message
        
        Example:
            >>> stats = pipeline.get_memory_stats()
            >>> stats['total_turns']
            42
        """
        if not self.memory:
            return {"error": "Memory is disabled"}
        
        try:
            return self.memory.get_summary()
        except Exception as e:
            logger.error(f"Error getting memory stats: {str(e)}")
            return {"error": str(e)}
    
    def clear_memory(self) -> None:
        """
        Clear all conversation history.
        
        WARNING: This permanently deletes all saved conversations.
        
        Raises:
            Exception: If memory is disabled
        """
        if not self.memory:
            raise Exception("Memory is disabled")
        
        try:
            self.memory.clear_history()
        except Exception as e:
            logger.error(f"Error clearing memory: {str(e)}")
            raise Exception(f"Could not clear memory: {str(e)}")
    
    def search_memory(self, keyword: str) -> List[Dict]:
        """
        Search conversation history by keyword.
        
        Args:
            keyword: Search term
        
        Returns:
            List of matching conversations
        
        Example:
            >>> results = pipeline.search_memory("alien")
            >>> len(results)
            2
        """
        if not self.memory:
            return []
        
        try:
            return self.memory.search_by_keyword(keyword)
        except Exception as e:
            logger.error(f"Error searching memory: {str(e)}")
            return []
    
    def get_conversation_history(self, limit: Optional[int] = None) -> List[Dict]:
        """
        Get conversation history.
        
        Args:
            limit: Maximum number of turns to retrieve (None = all)
        
        Returns:
            List of conversation turns
        """
        if not self.memory:
            return []
        
        try:
            if limit:
                return self.memory.get_recent_turns(limit=limit)
            else:
                return self.memory.get_all_turns()
        except Exception as e:
            logger.error(f"Error getting conversation history: {str(e)}")
            return []