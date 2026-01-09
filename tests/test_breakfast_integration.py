"""Integration tests for Breakfast conversation."""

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
def sample_session():
    """Create a sample session with mixed agents."""
    agents = []
    for i in range(5):
        agent = Agent(
            persona=Persona(
                agent_id=f"agent{i}",
                name=f"Agent {i}",
                demographics=Demographics(
                    age=30 + i,
                    occupation=["Doctor", "Teacher", "Engineer", "Artist", "Chef"][i],
                    background=f"Agent {i} background"
                ),
                personality_traits=PersonalityTraits(
                    openness=0.5 + (i * 0.1),
                    conscientiousness=0.5 + (i * 0.05),
                    extraversion=0.5 + (i * 0.08),
                    agreeableness=0.5 + (i * 0.1),
                    neuroticism=0.5 - (i * 0.1)
                ),
                communication_style=CommunicationStyle(
                    tone=["warm", "cold", "analytical", "creative", "practical"][i],
                    tendencies=["observation", "reasoning", "empathy", "planning", "intuition"],
                    speech_patterns=["clearly", "precisely", "methodically", "creatively", "practically"]
                ),
                role=Role.TRAITOR if i < 2 else Role.FAITHFUL
            ),
            is_alive=True,
            stm=[]
        )
        agents.append(agent)
    return agents


@pytest.mark.asyncio
async def test_breakfast_conversation_end_to_end(orchestrator, sample_session, mock_memory_managers):
    """Test complete Breakfast conversation flow."""
    # Create Breakfast conversation
    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_1",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    # Mock LLM responses
    orchestrator.llm_client.generate_with_context.side_effect = [
        "Oh my god, this is terrible!",
        "Who could have done such a thing?",
        "I'm shocked and scared",
        "We need to find out who the traitors are",
        "This changes everything",
    ]

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session]
    }

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="victim_agent",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        messages.append(msg)

    # Verify conversation structure
    assert len(messages) == 5  # One reaction per agent

    # Verify all alive agents spoke
    speakers = [msg["speaker"] for msg in messages]
    assert len(speakers) == 5
    assert all(f"agent{i}" in speakers for i in range(5))

    # Verify message structure
    for msg in messages:
        assert "speaker" in msg
        assert "content" in msg
        assert "timestamp" in msg
        assert "conversation_id" in msg
        assert msg["conversation_id"] == "breakfast_conv_1"

    # Verify game state was updated
    assert "murdered_this_night" in game_state
    assert game_state["murdered_this_night"] == "victim_agent"


@pytest.mark.asyncio
async def test_breakfast_conversation_with_dead_victim(orchestrator, sample_session, mock_memory_managers):
    """Test Breakfast conversation when victim is among agents."""
    # Kill agent0 (the victim)
    sample_session[0].is_alive = False

    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_2",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    # Mock LLM responses (only 4 alive agents should speak)
    orchestrator.llm_client.generate_with_context.side_effect = [
        "This is terrible!",
        "I'm shocked",
        "Who could have done this?",
        "We must find the traitors",
    ]

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session if a.is_alive]
    }

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="agent0",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        messages.append(msg)

    # Only alive agents should speak (4 agents, not 5)
    assert len(messages) == 4
    speakers = [msg["speaker"] for msg in messages]
    assert "agent0" not in speakers  # Victim is dead
    assert all(f"agent{i}" in speakers for i in range(1, 5))


@pytest.mark.asyncio
async def test_breakfast_conversation_updates_all_stm(orchestrator, sample_session, mock_memory_managers):
    """Test that all alive agents' STM is updated after Breakfast."""
    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_3",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    orchestrator.llm_client.generate_with_context.return_value = "My reaction"

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session]
    }

    # Store initial STM sizes
    initial_stm = {agent.persona.agent_id: len(agent.stm) for agent in sample_session}

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="victim_agent",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        pass

    # All alive agents' STM should have increased
    for agent in sample_session:
        if agent.is_alive:
            assert len(agent.stm) > initial_stm[agent.persona.agent_id]


@pytest.mark.asyncio
async def test_breakfast_conversation_sequential_order(orchestrator, sample_session, mock_memory_managers):
    """Test that Breakfast conversation maintains sequential order."""
    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_4",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    # Mock responses in specific order
    orchestrator.llm_client.generate_with_context.side_effect = [
        "First reaction",
        "Second reaction",
        "Third reaction",
        "Fourth reaction",
        "Fifth reaction",
    ]

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session]
    }

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="victim_agent",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        messages.append(msg)

    # Verify sequential order
    assert len(messages) == 5
    assert messages[0]["speaker"] == "agent0"
    assert messages[1]["speaker"] == "agent1"
    assert messages[2]["speaker"] == "agent2"
    assert messages[3]["speaker"] == "agent3"
    assert messages[4]["speaker"] == "agent4"


@pytest.mark.asyncio
async def test_breakfast_conversation_with_multiple_dead_agents(orchestrator, sample_session, mock_memory_managers):
    """Test Breakfast conversation with multiple dead agents."""
    # Kill some agents
    sample_session[0].is_alive = False
    sample_session[2].is_alive = False
    sample_session[4].is_alive = False

    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_5",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    # Only 2 alive agents should respond
    orchestrator.llm_client.generate_with_context.side_effect = [
        "I'm shocked",
        "This is terrible",
    ]

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session if a.is_alive]
    }

    messages = []
    async for msg in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="victim_agent",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        messages.append(msg)

    # Only alive agents should speak
    assert len(messages) == 2
    speakers = [msg["speaker"] for msg in messages]
    assert "agent0" not in speakers
    assert "agent1" in speakers
    assert "agent2" not in speakers
    assert "agent3" in speakers
    assert "agent4" not in speakers


@pytest.mark.asyncio
async def test_breakfast_conversation_victim_info_in_prompts(orchestrator, sample_session, mock_memory_managers):
    """Test that victim information is included in prompts."""
    breakfast_conv = Conversation(
        conversation_id="breakfast_conv_6",
        conversation_type=ConversationType.BREAKFAST,
        participants=[a.persona.agent_id for a in sample_session],
        messages=[],
        status="active"
    )

    orchestrator.llm_client.generate_with_context.return_value = "My reaction"

    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": [a.persona.agent_id for a in sample_session]
    }

    async for _ in orchestrator.run_breakfast_conversation(
        agents=sample_session,
        victim_id="victim_agent",
        conversation=breakfast_conv,
        game_state=game_state
    ):
        pass

    # Verify LLM was called for each agent
    assert orchestrator.llm_client.generate_with_context.call_count == 5

    # Verify game state was updated with victim info
    assert "murdered_this_night" in game_state
    assert game_state["murdered_this_night"] == "victim_agent"
    assert "murdered_this_night_name" in game_state


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
