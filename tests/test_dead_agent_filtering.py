"""Tests for dead agent filtering across all conversation types."""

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
    """Create sample agents with mixed roles and states."""
    agents = []
    for i in range(5):
        agent = Agent(
            persona=Persona(
                agent_id=f"agent{i}",
                name=f"Agent {i}",
                demographics=Demographics(age=30 + i, occupation="Job", background=""),
                personality_traits=PersonalityTraits(),
                communication_style=CommunicationStyle(),
                role=Role.TRAITOR if i < 2 else Role.FAITHFUL
            ),
            is_alive=True,
            stm=[]
        )
        agents.append(agent)
    return agents


@pytest.fixture
def round_table_conversation():
    """Create a Round Table conversation."""
    return Conversation(
        conversation_id="rt_conv_1",
        conversation_type=ConversationType.ROUND_TABLE,
        participants=["agent0", "agent1", "agent2", "agent3", "agent4"],
        messages=[],
        status="active"
    )


@pytest.fixture
def tower_conversation():
    """Create a Tower conversation."""
    return Conversation(
        conversation_id="tower_conv_1",
        conversation_type=ConversationType.TOWER,
        participants=["agent0", "agent1"],
        messages=[],
        status="active"
    )


@pytest.fixture
def breakfast_conversation():
    """Create a Breakfast conversation."""
    return Conversation(
        conversation_id="breakfast_conv_1",
        conversation_type=ConversationType.BREAKFAST,
        participants=["agent0", "agent1", "agent2", "agent3", "agent4"],
        messages=[],
        status="active"
    )


@pytest.mark.asyncio
async def test_dead_agents_dont_speak_in_round_robin(orchestrator, sample_agents, round_table_conversation, mock_llm_client, mock_memory_managers):
    """Test that dead agents don't speak in round-robin conversations."""
    # Kill some agents
    sample_agents[0].is_alive = False
    sample_agents[2].is_alive = False

    mock_llm_client.generate_with_context.return_value = "Test response"

    messages = []
    async for msg in orchestrator.run_round_robin(
        agents=sample_agents,
        conversation=round_table_conversation,
        rounds=1,
        game_state={"day": 1, "phase": "round_table", "alive_players": []},
        location="Round Table"
    ):
        messages.append(msg)

    # Only alive agents should speak
    speakers = [msg["speaker"] for msg in messages]
    assert "agent0" not in speakers  # Dead
    assert "agent1" in speakers  # Alive
    assert "agent2" not in speakers  # Dead
    assert "agent3" in speakers  # Alive
    assert "agent4" in speakers  # Alive


@pytest.mark.asyncio
async def test_dead_agents_dont_speak_in_tower(orchestrator, sample_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test that dead traitors don't speak in Tower conversations."""
    # Kill one traitor
    sample_agents[0].is_alive = False

    mock_llm_client.generate_with_context.side_effect = [
        "I'm the only traitor",
        '{"target_name": "Agent Two", "reasoning": "They are suspicious"}'
    ]

    messages = []
    with pytest.raises(ValueError, match="At least 2 alive traitors required"):
        async for msg in orchestrator.run_tower_conversation(
            agents=sample_agents,
            conversation=tower_conversation,
            rounds=1,
            game_state={"day": 2, "phase": "tower", "alive_players": []}
        ):
            messages.append(msg)


@pytest.mark.asyncio
async def test_dead_agents_dont_speak_in_breakfast(orchestrator, sample_agents, breakfast_conversation, mock_llm_client, mock_memory_managers):
    """Test that dead agents don't speak in Breakfast conversations."""
    # Kill some agents
    sample_agents[0].is_alive = False
    sample_agents[2].is_alive = False

    mock_llm_client.generate_with_context.return_value = "My reaction"

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim_agent",
        conversation=breakfast_conversation,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        messages.append(msg)

    # Only alive agents should speak
    speakers = [msg["speaker"] for msg in messages]
    assert "agent0" not in speakers  # Dead
    assert "agent1" in speakers  # Alive
    assert "agent2" not in speakers  # Dead
    assert "agent3" in speakers  # Alive
    assert "agent4" in speakers  # Alive


@pytest.mark.asyncio
async def test_dead_agents_still_accessible_in_memory(orchestrator, sample_agents, memory_manager):
    """Test that dead agents' memories are still accessible."""
    # Add memories to all agents
    for agent in sample_agents:
        memory_manager.add_message(
            agent,
            "test_speaker",
            "Test message",
            "test_conv"
        )

    # Kill first agent
    sample_agents[0].is_alive = False

    # Dead agent's memories should still be accessible
    dead_agent_memories = memory_manager.get_recent_messages(sample_agents[0], limit=10)
    assert len(dead_agent_memories) > 0
    assert dead_agent_memories[0]["content"] == "Test message"


@pytest.mark.asyncio
async def test_all_dead_agents_in_round_robin(orchestrator, sample_agents, round_table_conversation):
    """Test round-robin with all agents dead."""
    # Kill all agents
    for agent in sample_agents:
        agent.is_alive = False

    messages = []
    async for msg in orchestrator.run_round_robin(
        agents=sample_agents,
        conversation=round_table_conversation,
        rounds=1,
        game_state={"day": 1, "phase": "round_table", "alive_players": []},
        location="Round Table"
    ):
        messages.append(msg)

    # Should have no messages
    assert len(messages) == 0


@pytest.mark.asyncio
async def test_all_dead_agents_in_breakfast(orchestrator, sample_agents, breakfast_conversation):
    """Test Breakfast with all agents dead."""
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
async def test_dead_agents_in_one_on_one(orchestrator, sample_agents, mock_llm_client, mock_memory_managers):
    """Test 1-on-1 conversation with dead agent."""
    conversation = Conversation(
        conversation_id="1on1_conv_1",
        conversation_type=ConversationType.AGENT_AGENT,
        participants=["agent0", "agent1"],
        messages=[],
        status="active"
    )

    # Kill first agent
    sample_agents[0].is_alive = False

    mock_llm_client.generate_with_context.return_value = "Test response"

    messages = []
    async for msg in orchestrator.run_one_on_one(
        agent1=sample_agents[0],
        agent2=sample_agents[1],
        conversation=conversation,
        rounds=1,
        game_state={"day": 1, "phase": "breakout", "alive_players": []}
    ):
        messages.append(msg)

    # Only alive agent should speak
    speakers = [msg["speaker"] for msg in messages]
    assert "agent0" not in speakers  # Dead
    assert "agent1" in speakers  # Alive


@pytest.mark.asyncio
async def test_dead_agents_multiple_conversations(orchestrator, sample_agents, mock_llm_client, mock_memory_managers):
    """Test dead agent filtering across multiple conversation types."""
    # Kill some agents
    sample_agents[0].is_alive = False
    sample_agents[2].is_alive = False

    mock_llm_client.generate_with_context.return_value = "Test response"

    # Test round-robin
    rt_conv = Conversation(
        conversation_id="rt_conv",
        conversation_type=ConversationType.ROUND_TABLE,
        participants=[a.persona.agent_id for a in sample_agents],
        messages=[],
        status="active"
    )

    rt_messages = []
    async for msg in orchestrator.run_round_robin(
        agents=sample_agents,
        conversation=rt_conv,
        rounds=1,
        game_state={"day": 1, "phase": "round_table", "alive_players": []},
        location="Round Table"
    ):
        rt_messages.append(msg)

    rt_speakers = [msg["speaker"] for msg in rt_messages]
    assert "agent0" not in rt_speakers
    assert "agent2" not in rt_speakers

    # Test breakfast
    bf_conv = Conversation(
        conversation_id="bf_conv",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_agents],
        messages=[],
        status="active"
    )

    bf_messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_agents,
        victim_id="victim",
        conversation=bf_conv,
        game_state={"day": 2, "phase": "breakfast", "alive_players": []}
    ):
        bf_messages.append(msg)

    bf_speakers = [msg["speaker"] for msg in bf_messages]
    assert "agent0" not in bf_speakers
    assert "agent2" not in bf_speakers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
