"""Conversation orchestration engine."""

import uuid
from typing import List, Dict, Any, Optional, AsyncGenerator
from datetime import datetime
from src.models.agent import Agent
from src.models.conversation import Conversation, ConversationType
from src.llm.openrouter_client import OpenRouterClient
from src.llm.prompts import build_agent_prompt, format_memories
from src.agents.memory_manager import MemoryManager
from src.storage.json_store import JSONStore


class ConversationOrchestrator:
    """Orchestrates conversations between agents."""

    def __init__(
        self,
        llm_client: Optional[OpenRouterClient] = None,
        memory_manager: Optional[MemoryManager] = None,
        store: Optional[JSONStore] = None
    ):
        """Initialize conversation orchestrator."""
        self.llm_client = llm_client or OpenRouterClient()
        self.memory_manager = memory_manager or MemoryManager()
        self.store = store or JSONStore()

    async def start_conversation(
        self,
        agents: List[Agent],
        conversation_type: ConversationType,
        initial_message: Optional[str] = None
    ) -> Conversation:
        """Start a new conversation between agents.

        Args:
            agents: List of participating agents
            conversation_type: Type of conversation
            initial_message: Optional initial message to add

        Returns:
            Created Conversation
        """
        conv_id = str(uuid.uuid4())
        participants = [agent.persona.agent_id for agent in agents]

        conversation = Conversation(
            conversation_id=conv_id,
            conversation_type=conversation_type,
            participants=participants,
            messages=[],
            created_at=datetime.now(),
            status="active"
        )

        # Add initial message if provided
        if initial_message:
            message = {
                "speaker": "user",
                "content": initial_message,
                "timestamp": datetime.now().isoformat(),
                "conversation_id": conv_id
            }
            conversation.messages.append(message)

        return conversation

    async def get_agent_response(
        self,
        agent: Agent,
        conversation_history: List[Dict[str, str]],
        game_state: Dict[str, Any],
        max_tokens: int = 512,
        temperature: float = 0.7,
        location: Optional[str] = None,
        participants: Optional[List[str]] = None,
        participant_names: Optional[Dict[str, str]] = None
    ) -> str:
        """Get a response from an agent.

        Args:
            agent: Agent to get response from
            conversation_history: Conversation message history
            game_state: Current game state
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            location: Current location (e.g., "Tower", "Breakfast")
            participants: List of participant IDs in current conversation
            participant_names: Optional mapping of agent IDs to names

        Returns:
            Agent's response
        """
        # Build system prompt with contextual memories
        query = f"Respond to conversation in {location or 'current location'}"
        memories = await self.memory_manager.retrieve_contextual_memories(
            agent=agent,
            query=query,
            location=location,
            participants=participants,
            day=game_state.get('day'),
            top_k=5
        )
        system_prompt = build_agent_prompt(
            agent.persona,
            memories,
            game_state,
            location=location,
            participants=participants,
            participant_names=participant_names
        )

        # Build message history
        messages = []
        for msg in conversation_history:
            role = "user" if msg["speaker"] != agent.persona.agent_id else "assistant"
            messages.append({"role": role, "content": msg["content"]})

        # Generate response
        response = await self.llm_client.generate_with_context(
            system_prompt,
            messages,
            max_tokens=max_tokens,
            temperature=temperature
        )

        # Update STM
        self.memory_manager.add_message(
            agent,
            agent.persona.agent_id,
            response,
            conversation_history[-1].get("conversation_id", "") if conversation_history else ""
        )

        return response

    async def run_round_robin(
        self,
        agents: List[Agent],
        conversation: Conversation,
        rounds: int = 1,
        game_state: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        location: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run a round-robin conversation.

        Args:
            agents: List of agents participating
            conversation: Conversation to run
            rounds: Number of rounds to run
            game_state: Current game state
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature
            location: Current location (e.g., "Round Table")

        Yields:
            Each message as it's generated
        """
        alive_agents = [a for a in agents if a.is_alive]

        if not alive_agents:
            return

        game_state = game_state or {}
        participants = [a.persona.agent_id for a in alive_agents]
        
        # Build participant name mapping
        participant_names = {a.persona.agent_id: a.persona.name for a in alive_agents}

        for round_num in range(rounds):
            for agent in alive_agents:
                # Get response
                response = await self.get_agent_response(
                    agent,
                    conversation.messages,
                    game_state,
                    max_tokens,
                    temperature,
                    location=location or "Round Table",
                    participants=participants,
                    participant_names=participant_names
                )

                # Create message
                message = {
                    "speaker": agent.persona.agent_id,
                    "content": response,
                    "timestamp": datetime.now().isoformat(),
                    "round": round_num + 1,
                    "conversation_id": conversation.conversation_id
                }

                # Add to conversation
                conversation.messages.append(message)

                # Yield for streaming
                yield message

    async def run_one_on_one(
        self,
        agent1: Agent,
        agent2: Agent,
        conversation: Conversation,
        rounds: int = 1,
        game_state: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        location: Optional[str] = "Private Conversation"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run a 1-on-1 conversation between two agents.

        Args:
            agent1: First agent
            agent2: Second agent
            conversation: Conversation to run
            rounds: Number of rounds to run
            game_state: Current game state
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature
            location: Current location (default: "Private Conversation")

        Yields:
            Each message as it's generated
        """
        game_state = game_state or {}
        agents = [agent1, agent2]
        participants = [agent1.persona.agent_id, agent2.persona.agent_id]

        for round_num in range(rounds):
            for agent in agents:
                if not agent.is_alive:
                    continue

                # Get response
                response = await self.get_agent_response(
                    agent,
                    conversation.messages,
                    game_state,
                    max_tokens,
                    temperature,
                    location=location,
                    participants=participants
                )

                # Create message
                message = {
                    "speaker": agent.persona.agent_id,
                    "content": response,
                    "timestamp": datetime.now().isoformat(),
                    "round": round_num + 1,
                    "conversation_id": conversation.conversation_id
                }

                # Add to conversation
                conversation.messages.append(message)

                # Yield for streaming
                yield message

    async def run_user_conversation(
        self,
        agent: Agent,
        user_message: str,
        conversation: Conversation,
        game_state: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """Run a user-agent conversation (producer interview).

        Args:
            agent: Agent to converse with
            user_message: User's message
            conversation: Conversation to run
            game_state: Current game state
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Agent's response message
        """
        game_state = game_state or {}

        # Add user message to conversation
        user_msg = {
            "speaker": "user",
            "content": user_message,
            "timestamp": datetime.now().isoformat(),
            "conversation_id": conversation.conversation_id
        }
        conversation.messages.append(user_msg)

        # Get agent response
        response = await self.get_agent_response(
            agent,
            conversation.messages,
            game_state,
            max_tokens,
            temperature
        )

        # Create message
        message = {
            "speaker": agent.persona.agent_id,
            "content": response,
            "timestamp": datetime.now().isoformat(),
            "conversation_id": conversation.conversation_id
        }

        # Add to conversation
        conversation.messages.append(message)

        return message

    def save_conversation(self, conversation: Conversation) -> None:
        """Save conversation to storage.
        
        Args:
            conversation: Conversation to save
        """
        self.store.save_conversation(
            conversation.conversation_id,
            conversation.model_dump(mode='json')
        )

    def load_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Load conversation from storage.

        Args:
            conversation_id: ID of conversation to load

        Returns:
            Loaded Conversation or None if not found
        """
        data = self.store.load_conversation(conversation_id)
        if data:
            return Conversation(**data)
        return None

    async def run_tower_conversation(
        self,
        agents: List[Agent],
        conversation: Conversation,
        rounds: int = 2,
        game_state: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run a Tower conversation (traitors only).

        Args:
            agents: List of all agents
            conversation: Conversation to run
            rounds: Number of discussion rounds
            game_state: Current game state
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature

        Yields:
            Each message as it's generated

        Returns:
            Murder target (str) after conversation
        """
        from src.models.agent import Role
        from src.llm.prompts import build_murder_decision_prompt

        # Filter for alive traitors only
        traitors = [a for a in agents if a.is_alive and a.persona.role == Role.TRAITOR]

        if len(traitors) < 2:
            raise ValueError("At least 2 alive traitors required for Tower conversation")

        game_state = game_state or {}
        participants = [t.persona.agent_id for t in traitors]
        
        # Build participant name mapping
        participant_names = {t.persona.agent_id: t.persona.name for t in traitors}

        # Run discussion rounds
        for round_num in range(rounds):
            for traitor in traitors:
                # Get response
                response = await self.get_agent_response(
                    traitor,
                    conversation.messages,
                    game_state,
                    max_tokens,
                    temperature,
                    location="Tower",
                    participants=participants,
                    participant_names=participant_names
                )

                # Create message
                message = {
                    "speaker": traitor.persona.agent_id,
                    "content": response,
                    "timestamp": datetime.now().isoformat(),
                    "round": round_num + 1,
                    "conversation_id": conversation.conversation_id
                }

                # Add to conversation
                conversation.messages.append(message)

                # Update only traitor's STM
                self.memory_manager.add_message(
                    traitor,
                    traitor.persona.agent_id,
                    response,
                    conversation.conversation_id
                )

                # Yield for streaming
                yield message

        # Extract murder target from conversation
        murder_prompt = build_murder_decision_prompt(
            [t.persona for t in traitors],
            conversation.messages
        )

        # Use LLM to decide murder target
        try:
            decision_response = await self.llm_client.generate_with_context(
                murder_prompt,
                [],
                max_tokens=200,
                temperature=0.3
            )

            # Parse JSON response
            import json
            decision = json.loads(decision_response)
            victim_name = decision.get("target_name", "")

            # Find agent ID by name
            victim_id = None
            for agent in agents:
                if agent.persona.name == victim_name and agent.is_alive:
                    victim_id = agent.persona.agent_id
                    break

            if victim_id:
                # Store murder decision in game state
                game_state["murder_target"] = victim_id
                game_state["murder_target_name"] = victim_name

        except Exception as e:
            # Fallback: random selection if LLM fails
            import random
            alive_faithful = [a for a in agents if a.is_alive and a.persona.role == Role.FAITHFUL]
            if alive_faithful:
                victim = random.choice(alive_faithful)
                victim_id = victim.persona.agent_id
                victim_name = victim.persona.name
                game_state["murder_target"] = victim_id
                game_state["murder_target_name"] = victim_name

        # Return murder target information
        yield {
            "type": "murder_decision",
            "victim_id": game_state.get("murder_target"),
            "victim_name": game_state.get("murder_target_name")
        }

    async def run_breakfast_conversation(
        self,
        agents: List[Agent],
        victim_id: str,
        conversation: Conversation,
        game_state: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run a Breakfast conversation (murder reveal).

        Args:
            agents: List of all agents
            victim_id: ID of murdered agent
            conversation: Conversation to run
            game_state: Current game state
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature

        Yields:
            Each message as it's generated
        """
        # Filter for alive agents only
        alive_agents = [a for a in agents if a.is_alive]

        if not alive_agents:
            return

        game_state = game_state or {}
        game_state["murdered_this_night"] = victim_id

        # Find victim name
        victim_name = "Unknown"
        for agent in agents:
            if agent.persona.agent_id == victim_id:
                victim_name = agent.persona.name
                break

        game_state["murdered_this_night_name"] = victim_name

        participants = [a.persona.agent_id for a in alive_agents]
        
        # Build participant name mapping
        participant_names = {a.persona.agent_id: a.persona.name for a in alive_agents}

        # Sequential reactions (not round-robin)
        for agent in alive_agents:
            # Get response
            response = await self.get_agent_response(
                agent,
                conversation.messages,
                game_state,
                max_tokens,
                temperature,
                location="Breakfast",
                participants=participants,
                participant_names=participant_names
            )

            # Create message
            message = {
                "speaker": agent.persona.agent_id,
                "content": response,
                "timestamp": datetime.now().isoformat(),
                "conversation_id": conversation.conversation_id
            }

            # Add to conversation
            conversation.messages.append(message)

            # Update agent's STM
            self.memory_manager.add_message(
                agent,
                agent.persona.agent_id,
                response,
                conversation.conversation_id
            )

            # Yield for streaming
            yield message
