"""
Handles conversation history storage and retrieval using TinyDB.

This module manages:
- Saving question-answer pairs
- Retrieving conversation history
- Searching past conversations
- Memory statistics and cleanup
"""

import logging
import uuid
from datetime import datetime
from typing import List, Dict, Optional

from tinydb import TinyDB, Query

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation history for context-aware responses.
    
    Stores Q&A pairs with metadata in TinyDB for persistent memory
    across sessions.
    
    Example:
        >>> memory = ConversationMemory("conversations.json")
        >>> memory.save_turn("What is AI?", "AI is...")
        >>> recent = memory.get_recent_turns(limit=5)
    """
    
    def __init__(self, db_path: str = "conversations.json"):
        """
        Initialize conversation memory database.
        
        Args:
            db_path: Path to TinyDB file (default: conversations.json)
        
        Raises:
            Exception: If database cannot be created/accessed
        """
        try:
            self.db = TinyDB(db_path)
            self.db_path = db_path
            logger.info(f"✓ Initialized ConversationMemory with database at {db_path}")
            print(f"✓ Initialized conversation memory")
        except Exception as e:
            logger.error(f"Failed to initialize ConversationMemory: {str(e)}")
            raise Exception(f"Could not initialize memory database: {str(e)}")
    
    def save_turn(self, question: str, answer: str, eval_metrics: dict = None) -> Dict:
        """
        Save a conversation turn (question-answer pair).
        
        Args:
            question: User's question
            answer: Assistant's answer
        
        Returns:
            Dictionary with saved turn including metadata
        
        Raises:
            ValueError: If question or answer is empty
            Exception: If database write fails
        
        Example:
            >>> turn = memory.save_turn("What books exist?", "The following books...")
            >>> turn['id']  # UUID
            >>> turn['timestamp']  # ISO timestamp
        """
        try:
            if not question or not question.strip():
                raise ValueError("question cannot be empty")
            
            if not answer or not answer.strip():
                raise ValueError("answer cannot be empty")
            
            turn = {
                'id': str(uuid.uuid4()),
                'question': question.strip(),
                'answer': answer.strip(),
                'timestamp': datetime.now().isoformat(),
            }
            if eval_metrics:
                turn['eval'] = eval_metrics

            self.db.insert(turn)
            logger.info(f"✓ Saved conversation turn {turn['id']}")
            
            return turn
            
        except ValueError as e:
            logger.error(f"Validation error saving turn: {str(e)}")
            raise ValueError(f"Could not save turn: {str(e)}")
        except Exception as e:
            logger.error(f"Database error saving turn: {str(e)}")
            raise Exception(f"Could not save conversation: {str(e)}")
    
    def get_all_turns(self) -> List[Dict]:
        """
        Get all conversation turns.
        
        Returns:
            List of all Q&A turns in order of insertion
        
        Raises:
            Exception: If database read fails
        """
        try:
            turns = self.db.all()
            logger.debug(f"Retrieved {len(turns)} total turns from memory")
            return turns
        except Exception as e:
            logger.error(f"Database error reading all turns: {str(e)}")
            raise Exception(f"Could not retrieve conversation history: {str(e)}")
    
    def get_recent_turns(self, limit: int = 5) -> List[Dict]:
        """
        Get recent conversation turns (last N conversations).
        
        Useful for including recent context in LLM prompts without
        overwhelming the token budget.
        
        Args:
            limit: Number of recent turns to retrieve (default: 5)
        
        Returns:
            List of recent turns (up to limit)
        
        Raises:
            ValueError: If limit is invalid
            Exception: If database read fails
        
        Example:
            >>> recent = memory.get_recent_turns(limit=5)
            >>> len(recent) <= 5
            True
        """
        try:
            if limit < 1:
                raise ValueError("limit must be >= 1")
            
            all_turns = self.get_all_turns()
            recent = all_turns[-limit:] if all_turns else []
            
            logger.debug(f"Retrieved {len(recent)} recent turns")
            return recent
            
        except ValueError as e:
            logger.error(f"Validation error getting recent turns: {str(e)}")
            raise ValueError(f"Invalid limit: {str(e)}")
        except Exception as e:
            logger.error(f"Error getting recent turns: {str(e)}")
            raise Exception(f"Could not retrieve recent turns: {str(e)}")
    
    def format_for_context(self, turns: Optional[List[Dict]] = None) -> str:
        """
        Format conversation history for LLM context.
        
        Converts list of turns into a formatted string suitable for
        inclusion in LLM prompts.
        
        Args:
            turns: List of turns to format. If None, uses all turns.
        
        Returns:
            Formatted conversation history string
        
        Example:
            >>> context = memory.format_for_context(turns=recent)
            >>> context
            'Past conversations with user and assistant:
            
             Q: What is AI?
             A: AI is...'
        """
        try:
            if turns is None:
                turns = self.get_all_turns()
            
            if not turns:
                return "No previous conversations."
            
            context_parts = ["Past conversations with user and assistant:\n"]
            for turn in turns:
                context_parts.append(f"Q: {turn['question']}")
                context_parts.append(f"A: {turn['answer']}\n")
            
            result = "\n".join(context_parts)
            logger.debug(f"Formatted {len(turns)} turns for LLM context")
            
            return result
            
        except Exception as e:
            logger.error(f"Error formatting context: {str(e)}")
            raise Exception(f"Could not format conversation context: {str(e)}")
    
    def clear_history(self) -> int:
        """
        Clear all conversation history.
        
        WARNING: This permanently deletes all saved conversations.
        
        Returns:
            Number of turns deleted
        
        Raises:
            Exception: If deletion fails
        """
        try:
            count = len(self.db)
            self.db.truncate()
            logger.warning(f"Cleared {count} conversation turns from memory")
            print(f"✓ Cleared {count} conversations from memory")
            
            return count
            
        except Exception as e:
            logger.error(f"Error clearing memory: {str(e)}")
            raise Exception(f"Could not clear memory: {str(e)}")
    
    def search_by_keyword(self, keyword: str) -> List[Dict]:
        """
        Search past conversations by keyword.
        
        Searches both questions and answers for the keyword (case-insensitive).
        
        Args:
            keyword: Search term
        
        Returns:
            List of turns matching the keyword
        
        Raises:
            ValueError: If keyword is empty
            Exception: If search fails
        
        Example:
            >>> results = memory.search_by_keyword("alien")
            >>> len(results)  # Number of conversations about aliens
            2
        """
        try:
            if not keyword or not keyword.strip():
                raise ValueError("keyword cannot be empty")
            
            keyword_lower = keyword.lower().strip()
            Question = Query()
            
            results = self.db.search(
                (Question.question.test(lambda x: keyword_lower in x.lower())) |
                (Question.answer.test(lambda x: keyword_lower in x.lower()))
            )
            
            logger.info(f"✓ Found {len(results)} conversations matching '{keyword}'")
            return results
            
        except ValueError as e:
            logger.error(f"Validation error in search: {str(e)}")
            raise ValueError(f"Invalid search: {str(e)}")
        except Exception as e:
            logger.error(f"Search error: {str(e)}")
            raise Exception(f"Could not search memory: {str(e)}")
    
    def get_summary(self) -> Dict:
        """
        Get conversation statistics.
        
        Returns:
            Dictionary with conversation stats:
            - total_turns: Number of saved conversations
            - first_turn: Timestamp of first conversation
            - last_turn: Timestamp of last conversation
            - memory_file: Path to database file
        
        Example:
            >>> stats = memory.get_summary()
            >>> stats['total_turns']
            42
            >>> stats['memory_file']
            'conversations.json'
        """
        try:
            turns = self.get_all_turns()
            
            summary = {
                'total_turns': len(turns),
                'first_turn': turns[0]['timestamp'] if turns else None,
                'last_turn': turns[-1]['timestamp'] if turns else None,
                'memory_file': self.db_path,
            }
            
            logger.debug(f"Generated memory summary: {summary['total_turns']} turns")
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            raise Exception(f"Could not generate memory summary: {str(e)}")
    
    def delete_turn(self, turn_id: str) -> bool:
        """
        Delete a specific conversation turn by ID.
        
        Args:
            turn_id: UUID of the turn to delete
        
        Returns:
            True if deleted, False if not found
        
        Raises:
            Exception: If deletion fails
        """
        try:
            TurnID = Query()
            deleted = self.db.remove(TurnID.id == turn_id)
            
            if deleted:
                logger.info(f"✓ Deleted turn {turn_id}")
                return True
            else:
                logger.warning(f"Turn {turn_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"Error deleting turn: {str(e)}")
            raise Exception(f"Could not delete turn: {str(e)}")