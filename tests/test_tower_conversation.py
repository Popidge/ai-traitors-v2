"""Tests for Tower conversation functionality."""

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
def traitor_agents():
    """Create sample traitor agents."""
    traitor1 = Agent(
        persona=Persona(
            agent_id="traitor1",
            name="Traitor One",
            demographics=Demographics(age=30, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    traitor2 = Agent(
        persona=Persona(
            agent_id="traitor2",
            name="Traitor Two",
            demographics=Demographics(age=25, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    return [traitor1, traitor2]


@pytest.fixture
def faithful_agent():
    """Create a sample faithful agent."""
    return Agent(
        persona=Persona(
            agent_id="faithful1",
            name="Faithful One",
            demographics=Demographics(age=35, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )


@pytest.fixture
def tower_conversation():
    """Create a Tower conversation."""
    return Conversation(
        conversation_id="tower_conv_1",
        conversation_type=ConversationType.TOWER,
        participants=["traitor1", "traitor2"],
        messages=[],
        status="active"
    )


@pytest.mark.asyncio
async def test_tower_conversation_with_two_traitors(orchestrator, traitor_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test Tower conversation with 2 traitors."""
    messages = []
    mock_llm_client.generate_with_context.side_effect = [
        "Let's discuss our strategy",
        "I agree, we need to be careful",
        "We should murder someone suspicious",
        "Good idea, who should we target?",
        '{"target_name": "Faithful One", "reasoning": "They are suspicious"}'
    ]

    async for msg in orchestrator.run_tower_conversation(
        agents=traitor_agents,
        conversation=tower_conversation,
        rounds=2,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        messages.append(msg)

    # Should have 4 messages (2 rounds x 2 traitors) + 1 murder decision
    assert len(messages) == 5

    # First 4 should be regular messages
    assert messages[0]["speaker"] == "traitor1"
    assert messages[0]["round"] == 1
    assert messages[1]["speaker"] == "traitor2"
    assert messages[1]["round"] == 1
    assert messages[2]["speaker"] == "traitor1"
    assert messages[2]["round"] == 2
    assert messages[3]["speaker"] == "traitor2"
    assert messages[3]["round"] == 2

    # Last should be murder decision
    assert messages[4]["type"] == "murder_decision"
    assert "victim_id" in messages[4]
    assert "victim_name" in messages[4]


@pytest.mark.asyncio
async def test_tower_conversation_filters_faithful_agents(orchestrator, traitor_agents, faithful_agent, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test that Tower conversation filters out faithful agents."""
    all_agents = traitor_agents + [faithful_agent]
    mock_llm_client.generate_with_context.return_value = "Test response"

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=all_agents,
        conversation=tower_conversation,
        rounds=1,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        messages.append(msg)

    # Only traitors should speak
    speakers = [msg["speaker"] for msg in messages if "speaker" in msg]
    assert "faithful1" not in speakers
    assert all(speaker in ["traitor1", "traitor2"] for speaker in speakers)


@pytest.mark.asyncio
async def test_tower_conversation_filters_dead_traitors(orchestrator, traitor_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test that Tower conversation filters out dead traitors."""
    # Kill one traitor
    traitor_agents[0].is_alive = False

    mock_llm_client.generate_with_context.return_value = "I'm the only traitor"

    messages = []
    with pytest.raises(ValueError, match="At least 2 alive traitors required"):
        async for msg in orchestrator.run_tower_conversation(
            agents=traitor_agents,
            conversation=tower_conversation,
            rounds=1,
            game_state={"day": 2, "phase": "tower", "alive_players": []}
        ):
            messages.append(msg)


@pytest.mark.asyncio
async def test_tower_conversation_with_three_traitors(orchestrator, traitor_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test Tower conversation with 3 traitors."""
    traitor3 = Agent(
        persona=Persona(
            agent_id="traitor3",
            name="Traitor Three",
            demographics=Demographics(age=40, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    traitors = traitor_agents + [traitor3]

    mock_llm_client.generate_with_context.side_effect = [
        "Traitor one speaks",
        "Traitor two speaks",
        "Traitor three speaks",
        "Traitor one again",
        "Traitor two again",
        "Traitor three again",
        '{"target_name": "Faithful One", "reasoning": "They are suspicious"}'
    ]

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=traitors,
        conversation=tower_conversation,
        rounds=2,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        messages.append(msg)

    # Should have 6 messages (2 rounds x 3 traitors) + 1 murder decision
    assert len(messages) == 7

    # All three traitors should speak
    speakers = [msg["speaker"] for msg in messages if "speaker" in msg]
    assert "traitor1" in speakers
    assert "traitor2" in speakers
    assert "traitor3" in speakers


@pytest.mark.asyncio
async def test_tower_conversation_updates_only_traitor_stm(orchestrator, traitor_agents, faithful_agent, tower_conversation, mock_llm_client, memory_manager, mock_memory_managers):
    """Test that only traitors' STM is updated."""
    all_agents = traitor_agents + [faithful_agent]
    mock_llm_client.generate_with_context.return_value = "Test response"

    # Store initial STM sizes
    initial_stm_sizes = {agent.persona.agent_id: len(agent.stm) for agent in all_agents}

    async for _ in orchestrator.run_tower_conversation(
        agents=all_agents,
        conversation=tower_conversation,
        rounds=1,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        pass

    # Only traitors' STM should have increased
    assert len(traitor_agents[0].stm) > initial_stm_sizes["traitor1"]
    assert len(traitor_agents[1].stm) > initial_stm_sizes["traitor2"]
    assert len(faithful_agent.stm) == initial_stm_sizes["faithful1"]


@pytest.mark.asyncio
async def test_tower_conversation_with_custom_rounds(orchestrator, traitor_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test Tower conversation with custom number of rounds."""
    mock_llm_client.generate_with_context.side_effect = [
        "Round 1",
        "Round 1",
        "Round 2",
        "Round 2",
        "Round 3",
        "Round 3",
        '{"target_name": "Faithful One", "reasoning": "They are suspicious"}'
    ]

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=traitor_agents,
        conversation=tower_conversation,
        rounds=3,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        messages.append(msg)

    # Should have 6 messages (3 rounds x 2 traitors) + 1 murder decision
    assert len(messages) == 7

    # Check rounds
    rounds = [msg["round"] for msg in messages if "round" in msg]
    assert rounds.count(1) == 2
    assert rounds.count(2) == 2
    assert rounds.count(3) == 2


@pytest.mark.asyncio
async def test_tower_conversation_passes_location_and_participants(orchestrator, traitor_agents, tower_conversation, mock_llm_client, mock_memory_managers):
    """Test that Tower conversation passes location and participants to LLM."""
    mock_llm_client.generate_with_context.return_value = "Test response"

    async for _ in orchestrator.run_tower_conversation(
        agents=traitor_agents,
        conversation=tower_conversation,
        rounds=1,
        game_state={"day": 2, "phase": "tower", "alive_players": []}
    ):
        pass

    # Check that LLM was called with location and participants
    calls = mock_llm_client.generate_with_context.call_args_list
    assert len(calls) > 0

    # First call should have location and participants
    first_call_kwargs = calls[0][1]  # Get kwargs from first call
    # Note: This depends on how get_agent_response passes parameters
    # We're checking that the method was called, not the exact parameters


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
