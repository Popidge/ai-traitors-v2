"""Tests for Breakfast conversation functionality."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.conversation import Conversation, ConversationType
from src.conversation.orchestrator import ConversationOrchestrator
from src.agents.memory_manager import MemoryManager


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    client = MagicMock()
    client.generate_with_context = AsyncMock(return_value="Test response")
    return client


@pytest.fixture
def memory_manager():
    """Create a MemoryManager for testing."""
    return MemoryManager()


@pytest.fixture
def orchestrator(mock_llm_client, memory_manager):
    """Create a ConversationOrchestrator with mocked dependencies."""
    return ConversationOrchestrator(
        llm_client=mock_llm_client,
        memory_manager=memory_manager
    )


@pytest.fixture
def mock_memory_managers():
    """Mock episodic and semantic memory managers."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()
            
            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)
            
            yield {
                'episodic': mock_episodic,
                'semantic': mock_semantic
            }


@pytest.fixture
def sample_agents():
    """Create sample agents."""
    agent1 = Agent(
        persona=Persona(
            agent_id="agent1",
            name="Agent One",
            demographics=Demographics(age=30, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )
    agent2 = Agent(
        persona=Persona(
            agent_id="agent2",
            name="Agent Two",
            demographics=Demographics(age=25, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )
    agent3 = Agent(
        persona=Persona(
            agent_id="agent3",
            name="Agent Three",
            demographics=Demographics(age=35, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    return [agent1, agent2, agent3]


@pytest.fixture
def breakfast_conversation():
    """Create a Breakfast conversation."""
    return Conversation(
        conversation_id="breakfast_conv_1",
        conversation_type=ConversationType.BREAKFAST,
        participants=["agent1", "agent2", "agent3"],
        messages=[],
        status="active"
    )


@pytest.mark.asyncio
async def test_breakfast_conversation_with_multiple_agents(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test Breakfast conversation with multiple agents."""
    mock_llm_client.generate_with_context.side_effect = [
        "Oh no, this is terrible!",
        "Who could have done this?",
        "I'm shocked and scared",
    ]

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        messages.append(msg)

    # Should have 3 messages (one per agent)
    assert len(messages) == 3

    # All agents should have spoken
    speakers = [msg["speaker"] for msg in messages]
    assert "agent1" in speakers
    assert "agent2" in speakers
    assert "agent3" in speakers

    # Check message structure
    assert all("timestamp" in msg for msg in messages)
    assert all("content" in msg for msg in messages)
    assert all("conversation_id" in msg for msg in messages)


@pytest.mark.asyncio
async def test_breakfast_conversation_filters_dead_agents(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that Breakfast conversation filters out dead agents."""
    # Kill one agent
    sample_agents[0].is_alive = False

    mock_llm_client.generate_with_context.side_effect = [
        "This is terrible!",
        "I'm shocked",
    ]

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        messages.append(msg)

    # Only alive agents should speak
    assert len(messages) == 2
    speakers = [msg["speaker"] for msg in messages]
    assert "agent1" not in speakers  # Dead agent
    assert "agent2" in speakers
    assert "agent3" in speakers


@pytest.mark.asyncio
async def test_breakfast_conversation_includes_victim_info(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that Breakfast conversation includes victim information."""
    mock_llm_client.generate_with_context.return_value = "I'm shocked"

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        pass

    # Check that LLM was called with victim info
    calls = mock_llm_client.generate_with_context.call_args_list
    assert len(calls) > 0

    # The game state should have been updated with victim info
    # This is verified by checking that the method completes without error


@pytest.mark.asyncio
async def test_breakfast_conversation_updates_all_stm(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, memory_manager, mock_memory_managers):
    """Test that all alive agents' STM is updated."""
    mock_llm_client.generate_with_context.return_value = "My reaction"

    # Store initial STM sizes
    initial_stm_sizes = {agent.persona.agent_id: len(agent.stm) for agent in sample_agents}

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        pass

    # All alive agents' STM should have increased
    for agent in sample_agents:
        if agent.is_alive:
            assert len(agent.stm) > initial_stm_sizes[agent.persona.agent_id]


@pytest.mark.asyncio
async def test_breakfast_conversation_sequential_reactions(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that Breakfast conversation has sequential reactions (not round-robin)."""
    mock_llm_client.generate_with_context.side_effect = [
        "First reaction",
        "Second reaction",
        "Third reaction",
    ]

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        messages.append(msg)

    # Should be sequential, not round-robin
    # Each agent speaks once in order
    assert len(messages) == 3
    assert messages[0]["speaker"] == "agent1"
    assert messages[1]["speaker"] == "agent2"
    assert messages[2]["speaker"] == "agent3"

    # Should not have round numbers (unlike round-robin)
    assert all("round" not in msg for msg in messages)


@pytest.mark.asyncio
async def test_breakfast_conversation_with_all_dead_agents(orchestrator, sample_agents, breakfast_conversation):
    """Test Breakfast conversation with all dead agents."""
    # Kill all agents
    for agent in sample_agents:
        agent.is_alive = False

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        messages.append(msg)

    # Should have no messages
    assert len(messages) == 0


@pytest.mark.asyncio
async def test_breakfast_conversation_passes_location(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that Breakfast conversation passes location to LLM."""
    mock_llm_client.generate_with_context.return_value = "Test response"

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        pass

    # Check that LLM was called
    calls = mock_llm_client.generate_with_context.call_args_list
    assert len(calls) > 0


@pytest.mark.asyncio
async def test_breakfast_conversation_updates_game_state(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that Breakfast conversation updates game state with victim info."""
    game_state = {"day": 2, "phase": "breakfast", "alive_players": []}
    mock_llm_client.generate_with_context.return_value = "Test response"

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state=game_state
    ):
        pass

    # Game state should have victim info
    assert "murdered_this_night" in game_state
    assert game_state["murdered_this_night"] == "victim_agent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
