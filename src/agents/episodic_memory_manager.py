"""Episodic memory management for agents."""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from src.models.memory import EpisodicMemory
from src.storage.sqlite_store import SQLiteStore
from src.llm.embedding_client import EmbeddingClient
from src.config import config


class EpisodicMemoryManager:
    """Manager for agent episodic memory with vector search capabilities."""

    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        embedding_client: Optional[EmbeddingClient] = None
    ):
        """Initialize episodic memory manager.
        
        Args:
            store: SQLite store instance. If None, creates default.
            embedding_client: Embedding client instance. If None, creates default.
        """
        self.store = store or SQLiteStore()
        self.embedding_client = embedding_client or EmbeddingClient()

    async def store_memory(
        self,
        memory: EpisodicMemory,
        generate_embedding: bool = True
    ) -> None:
        """Store an episodic memory with optional embedding generation.
        
        Args:
            memory: EpisodicMemory object to store
            generate_embedding: Whether to generate embedding if not present
        """
        # Generate embedding if not present and requested
        if generate_embedding and memory.embedding is None:
            text_to_embed = f"{memory.summary}. Participants: {', '.join(memory.participants)}"
            memory.embedding = await self.embedding_client.embed(text_to_embed)
        
        # Store in SQLite
        self.store.store_episodic_memory(
            memory_id=memory.memory_id,
            agent_id=memory.agent_id,
            day_number=memory.day_number,
            memory_type=memory.memory_type,
            summary=memory.summary,
            participants=memory.participants,
            emotional_valence=memory.emotional_valence,
            suspicion_delta=memory.suspicion_delta,
            embedding=memory.embedding
        )

    async def retrieve_relevant(
        self,
        agent_id: str,
        query: str,
        day_range: Optional[Tuple[int, int]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant memories using vector similarity search.
        
        Args:
            agent_id: ID of the agent to retrieve memories for
            query: Query text for similarity search
            day_range: Optional tuple of (min_day, max_day) to filter by day
            top_k: Maximum number of memories to return
            
        Returns:
            List of memory dictionaries with similarity scores
        """
        # Generate embedding for query
        query_embedding = await self.embedding_client.embed(query)
        
        # Retrieve from store
        memories = self.store.retrieve_relevant_memories(
            agent_id=agent_id,
            query_embedding=query_embedding,
            day_range=day_range,
            top_k=top_k
        )
        
        return memories

    def get_memories_by_day(
        self,
        agent_id: str,
        day: int
    ) -> List[Dict[str, Any]]:
        """Get all memories from a specific day.
        
        Args:
            agent_id: ID of the agent
            day: Day number to retrieve memories for
            
        Returns:
            List of memory dictionaries
        """
        return self.store.get_memories_by_day(agent_id, day)

    def get_memories_by_type(
        self,
        agent_id: str,
        memory_type: str
    ) -> List[Dict[str, Any]]:
        """Get memories filtered by type.
        
        Args:
            agent_id: ID of the agent
            memory_type: Type of memory to filter (conversation, observation, murder, vote)
            
        Returns:
            List of memory dictionaries
        """
        return self.store.get_memories_by_type(agent_id, memory_type)

    async def retrieve_relevant_by_type(
        self,
        agent_id: str,
        query: str,
        memory_type: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant memories of a specific type using vector search.
        
        Args:
            agent_id: ID of the agent to retrieve memories for
            query: Query text for similarity search
            memory_type: Type of memory to filter
            top_k: Maximum number of memories to return
            
        Returns:
            List of memory dictionaries with similarity scores
        """
        # Get all memories of the specified type
        all_memories = self.get_memories_by_type(agent_id, memory_type)
        
        if not all_memories:
            return []
        
        # Generate embedding for query (for future vector similarity implementation)
        query_embedding = await self.embedding_client.embed(query)
        
        # For now, return memories without similarity scores
        # Note: SQLite store doesn't return embeddings in get_memories_by_type
        # Future implementation will calculate cosine similarity here
        return all_memories[:top_k]

    def get_all_agent_memories(
        self,
        agent_id: str
    ) -> List[Dict[str, Any]]:
        """Get all memories for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            List of all memory dictionaries for the agent
        """
        # This is a convenience method that retrieves memories across all days
        # Since SQLiteStore doesn't have a direct method, we'll query by type
        all_memories = []
        for memory_type in ['conversation', 'observation', 'murder', 'vote']:
            memories = self.get_memories_by_type(agent_id, memory_type)
            all_memories.extend(memories)
        
        # Sort by day number
        all_memories.sort(key=lambda m: m['day_number'])
        
        return all_memories

    def get_memories_by_participants(
        self,
        agent_id: str,
        participant_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Get memories involving specific participants.
        
        Args:
            agent_id: ID of the agent
            participant_ids: List of participant IDs to filter by
            
        Returns:
            List of memory dictionaries involving any of the specified participants
        """
        all_memories = self.get_all_agent_memories(agent_id)
        
        # Filter by participants
        filtered_memories = []
        for memory in all_memories:
            memory_participants = set(memory.get('participants', []))
            if any(pid in memory_participants for pid in participant_ids):
                filtered_memories.append(memory)
        
        return filtered_memories

    def get_memories_by_emotional_valence(
        self,
        agent_id: str,
        min_valence: float = -1.0,
        max_valence: float = 1.0
    ) -> List[Dict[str, Any]]:
        """Get memories within an emotional valence range.
        
        Args:
            agent_id: ID of the agent
            min_valence: Minimum emotional valence (default: -1.0)
            max_valence: Maximum emotional valence (default: 1.0)
            
        Returns:
            List of memory dictionaries within the valence range
        """
        all_memories = self.get_all_agent_memories(agent_id)
        
        # Filter by emotional valence
        filtered_memories = []
        for memory in all_memories:
            valence = memory.get('emotional_valence')
            if valence is not None and min_valence <= valence <= max_valence:
                filtered_memories.append(memory)
        
        return filtered_memories

    def delete_agent_memories(self, agent_id: str) -> None:
        """Delete all memories for an agent.
        
        Args:
            agent_id: ID of the agent whose memories to delete
        """
        self.store.delete_agent_memories(agent_id)

    def get_memory_count(self, agent_id: str) -> int:
        """Get total number of memories for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            Total count of memories
        """
        return len(self.get_all_agent_memories(agent_id))

    def get_memory_count_by_type(
        self,
        agent_id: str,
        memory_type: str
    ) -> int:
        """Get number of memories of a specific type for an agent.
        
        Args:
            agent_id: ID of the agent
            memory_type: Type of memory to count
            
        Returns:
            Count of memories of the specified type
        """
        return len(self.get_memories_by_type(agent_id, memory_type))

    async def consolidate_stm_to_episodic(
        self,
        agent_id: str,
        stm_messages: List[Dict[str, Any]],
        day_number: int,
        memory_type: str = "conversation"
    ) -> List[EpisodicMemory]:
        """Consolidate short-term memory messages into episodic memories.
        
        This is a helper method for the sleep consolidation process.
        It creates episodic memories from STM messages with embeddings.
        
        Args:
            agent_id: ID of the agent
            stm_messages: List of STM messages to consolidate
            day_number: Current day number
            memory_type: Type of memory to create
            
        Returns:
            List of created EpisodicMemory objects
        """
        if not stm_messages:
            return []
        
        # Group messages by conversation_id or participants
        grouped_messages = self._group_stm_messages(stm_messages)
        
        # Create episodic memories for each group
        episodic_memories = []
        for group_key, messages in grouped_messages.items():
            # Extract participants from messages
            participants = set()
            for msg in messages:
                participants.add(msg.get('speaker', 'unknown'))
            
            # Create summary from messages
            summary = self._create_summary_from_messages(messages)
            
            # Create episodic memory
            memory = EpisodicMemory(
                agent_id=agent_id,
                day_number=day_number,
                memory_type=memory_type,
                summary=summary,
                participants=list(participants)
            )
            
            # Store with embedding
            await self.store_memory(memory, generate_embedding=True)
            episodic_memories.append(memory)
        
        return episodic_memories

    def _group_stm_messages(
        self,
        stm_messages: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Group STM messages by conversation_id or participants.
        
        Args:
            stm_messages: List of STM messages
            
        Returns:
            Dictionary mapping group keys to message lists
        """
        grouped = {}
        
        for msg in stm_messages:
            # Use conversation_id if available, otherwise use speaker
            key = msg.get('conversation_id', msg.get('speaker', 'unknown'))
            
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(msg)
        
        return grouped

    def _create_summary_from_messages(
        self,
        messages: List[Dict[str, Any]]
    ) -> str:
        """Create a summary from a list of messages.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Summary string
        """
        if not messages:
            return ""
        
        # Simple summary: concatenate key messages
        # In a full implementation, this would use an LLM to generate a better summary
        summary_parts = []
        for msg in messages:
            speaker = msg.get('speaker', 'Unknown')
            content = msg.get('content', '')
            summary_parts.append(f"{speaker}: {content}")
        
        return " | ".join(summary_parts)

    def close(self) -> None:
        """Close database connection."""
        if self.store:
            self.store.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
