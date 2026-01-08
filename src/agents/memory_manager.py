"""Memory management for agents."""

from typing import List, Dict, Any, Optional
from datetime import datetime
from src.models.agent import Agent
from src.storage.json_store import JSONStore
from src.config import config


class MemoryManager:
    """Manager for agent short-term memory."""

    def __init__(self, store: Optional[JSONStore] = None):
        """Initialize memory manager."""
        self.store = store or JSONStore()

    def add_message(
        self,
        agent: Agent,
        speaker: str,
        content: str,
        conversation_id: str = ""
    ) -> None:
        """Add a message to agent's short-term memory.

        Args:
            agent: Agent to add message to
            speaker: Speaker of the message
            content: Message content
            conversation_id: ID of the conversation
        """
        message = {
            "speaker": speaker,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "conversation_id": conversation_id
        }
        agent.stm.append(message)

    def get_recent_messages(
        self,
        agent: Agent,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get recent messages from agent's short-term memory.

        Args:
            agent: Agent to get messages from
            limit: Maximum number of messages to return

        Returns:
            List of recent messages
        """
        return agent.stm[-limit:] if agent.stm else []

    def get_messages_by_conversation(
        self,
        agent: Agent,
        conversation_id: str
    ) -> List[Dict[str, Any]]:
        """Get all messages from a specific conversation.

        Args:
            agent: Agent to get messages from
            conversation_id: ID of the conversation

        Returns:
            List of messages from the conversation
        """
        return [
            msg for msg in agent.stm
            if msg.get("conversation_id") == conversation_id
        ]

    def clear_stm(self, agent: Agent) -> None:
        """Clear agent's short-term memory.

        Args:
            agent: Agent to clear memory for
        """
        agent.stm = []

    def save_stm(self, agent: Agent, day: int) -> None:
        """Save agent's short-term memory to storage.

        Args:
            agent: Agent to save memory for
            day: Current day number
        """
        memory_data = {
            "agent_id": agent.persona.agent_id,
            "day": day,
            "messages": agent.stm,
            "current_context": {}
        }
        self.store.save_memory(agent.persona.agent_id, day, memory_data)

    def load_stm(self, agent: Agent, day: int) -> bool:
        """Load agent's short-term memory from storage.

        Args:
            agent: Agent to load memory for
            day: Day number to load

        Returns:
            True if loaded successfully, False otherwise
        """
        memory_data = self.store.load_memory(agent.persona.agent_id, day)
        if memory_data:
            agent.stm = memory_data.get("messages", [])
            return True
        return False

    def get_stm_token_count(self, agent: Agent) -> int:
        """Estimate token count of agent's short-term memory.

        Args:
            agent: Agent to count tokens for

        Returns:
            Estimated token count
        """
        total_chars = sum(len(msg.get("content", "")) for msg in agent.stm)
        return total_chars // 4  # Rough approximation: ~4 chars per token

    def truncate_stm(self, agent: Agent, max_tokens: Optional[int] = None) -> int:
        """Truncate short-term memory to fit within token limit.

        Args:
            agent: Agent to truncate memory for
            max_tokens: Maximum tokens to keep (uses config default if None)

        Returns:
            Number of messages removed
        """
        max_tokens = max_tokens or config.STM_TOKEN_LIMIT

        if self.get_stm_token_count(agent) <= max_tokens:
            return 0

        # Remove oldest messages until under limit
        removed = 0
        while self.get_stm_token_count(agent) > max_tokens and agent.stm:
            agent.stm.pop(0)
            removed += 1

        return removed

    def format_stm_for_prompt(self, agent: Agent, limit: int = 5) -> str:
        """Format short-term memory for inclusion in prompt.

        Args:
            agent: Agent to format memory for
            limit: Maximum number of messages to include

        Returns:
            Formatted memory string
        """
        if not agent.stm:
            return "No recent memories."

        recent_memories = agent.stm[-limit:]
        formatted = "Recent conversations:\n"
        for msg in recent_memories:
            speaker = msg.get('speaker', 'Unknown')
            content = msg.get('content', '')
            formatted += f"- {speaker}: {content}\n"

        return formatted

    def filter_memories_by_context(
        self,
        stm: List[Dict[str, Any]],
        conversation_type: str,
        participants: List[str]
    ) -> List[Dict[str, Any]]:
        """Filter memories based on conversation context.

        Args:
            stm: Short-term memory list
            conversation_type: Type of conversation (e.g., "tower", "breakfast", "private", "round_table")
            participants: List of participant IDs in current conversation

        Returns:
            Filtered memories
        """
        if not stm:
            return []

        # Filter based on conversation type
        if conversation_type == "tower":
            # Tower: Only show memories from traitors (participants)
            filtered = [
                msg for msg in stm
                if msg.get("speaker") in participants
            ]
        elif conversation_type == "breakfast":
            # Breakfast: Show all memories, but mark victim messages
            filtered = stm.copy()  # Show all memories
        elif conversation_type == "private":
            # Private: Only show memories involving current participants
            filtered = [
                msg for msg in stm
                if msg.get("speaker") in participants
            ]
        elif conversation_type == "round_table":
            # Round Table: Show all memories
            filtered = stm.copy()
        else:
            # Default: Show all memories
            filtered = stm.copy()

        return filtered
