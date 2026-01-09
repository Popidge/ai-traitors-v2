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

    async def retrieve_contextual_memories(
        self,
        agent: Agent,
        query: str,
        location: Optional[str] = None,
        participants: Optional[List[str]] = None,
        day: Optional[int] = None,
        top_k: int = 5
    ) -> str:
        """Retrieve and format contextual memories for an agent.

        Combines STM, episodic, and semantic memories with location and participant context.
        Agents have full access to all accumulated memories while being aware of their
        current location and conversation participants.

        Args:
            agent: Agent object with persona and STM
            query: Query text for episodic memory retrieval
            location: Current location (Tower, Breakfast, Private, Round Table)
            participants: List of participant IDs in current conversation
            day: Current day number (for filtering)
            top_k: Maximum episodic memories to retrieve

        Returns:
            Formatted memory string for prompt inclusion
        """
        from src.agents.episodic_memory_manager import EpisodicMemoryManager
        from src.agents.semantic_memory_manager import SemanticMemoryManager

        memory_parts = []

        # 1. Retrieve STM (recent messages)
        stm_memories = self.get_recent_messages(agent, limit=5)
        if stm_memories:
            stm_formatted = "Recent conversations:\n"
            for msg in stm_memories:
                speaker = msg.get('speaker', 'Unknown')
                content = msg.get('content', '')
                stm_formatted += f"- {speaker}: {content}\n"
            memory_parts.append(stm_formatted)

        # 2. Retrieve episodic memories (vector search)
        episodic_manager = EpisodicMemoryManager()
        try:
            episodic_memories = await episodic_manager.retrieve_relevant(
                agent_id=agent.persona.agent_id,
                query=query,
                top_k=top_k
            )
            if episodic_memories:
                episodic_formatted = "Relevant past memories:\n"
                for mem in episodic_memories:
                    day_num = mem.get('day_number', '?')
                    summary = mem.get('summary', '')
                    participants_list = mem.get('participants', [])
                    mem_type = mem.get('memory_type', 'conversation')
                    episodic_formatted += f"- Day {day_num} ({mem_type}): {summary}"
                    if participants_list:
                        episodic_formatted += f" (with {', '.join(participants_list)})"
                    episodic_formatted += "\n"
                memory_parts.append(episodic_formatted)
        finally:
            episodic_manager.close()

        # 3. Retrieve semantic memory (beliefs)
        semantic_manager = SemanticMemoryManager()
        semantic = semantic_manager.load_semantic_memory(agent.persona.agent_id)
        if semantic:
            semantic_formatted = "Your beliefs:\n"

            # Trustworthiness
            trust = semantic.core_beliefs.get('trustworthiness', {})
            if trust:
                semantic_formatted += "Trust levels:\n"
                for agent_id, level in trust.items():
                    semantic_formatted += f"  - {agent_id}: {level:.2f}\n"

            # Role suspicions
            suspicions = semantic.core_beliefs.get('role_suspicions', {})
            if suspicions:
                semantic_formatted += "Role suspicions:\n"
                for agent_id, suspicion in suspicions.items():
                    is_suspicious = suspicion.get('is_suspicious', False)
                    confidence = suspicion.get('confidence', 0.0)
                    if is_suspicious:
                        semantic_formatted += f"  - {agent_id}: suspicious (confidence: {confidence:.2f})\n"

            # Strategic insights
            if semantic.strategic_insights:
                semantic_formatted += "Strategic insights:\n"
                for insight in semantic.strategic_insights:
                    semantic_formatted += f"  - {insight}\n"

            memory_parts.append(semantic_formatted)

        # 4. Add location-specific context
        if location:
            if location == "Tower":
                context_note = "\nCONTEXT: You are in the Tower with your fellow traitors. You have full access to all your memories about all players, but remember only traitors are in this room."
            elif location == "Breakfast":
                victim_name = "someone"
                # Try to get victim name from participants or game state
                if participants and len(participants) > 0:
                    # In a real implementation, this would come from game_state
                    # For now, use a placeholder
                    victim_name = "someone"
                context_note = f"\nCONTEXT: You are at breakfast. {victim_name} was found murdered last night. You have full access to all your memories about all players as you react to this news."
            elif location == "Private Conversation":
                others = [p for p in (participants or []) if p != agent.persona.agent_id]
                others_str = ', '.join(others) if others else 'no one'
                context_note = f"\nCONTEXT: You are in a private conversation with {others_str}. You have full access to all your memories about all players, but only people in this room can hear you."
            elif location == "Round Table":
                context_note = "\nCONTEXT: You are at the Round Table with all the other agents. You have full access to all your memories as you discuss with everyone."
            else:
                context_note = f"\nCONTEXT: You are at {location}."

            memory_parts.append(context_note)

        # Combine all parts
        if not memory_parts:
            return "No memories available."

        return "\n".join(memory_parts)
