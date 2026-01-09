"""Integration tests for Tower conversation."""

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
    """Create a sample session with traitors and faithful agents."""
    # Create traitors
    traitor1 = Agent(
        persona=Persona(
            agent_id="traitor1",
            name="Traitor One",
            demographics=Demographics(age=30, occupation="Doctor", background="A cunning traitor"),
            personality_traits=PersonalityTraits(openness=0.6, conscientiousness=0.4, extraversion=0.7, agreeableness=0.3, neuroticism=0.5),
            communication_style=CommunicationStyle(tone="manipulative", tendencies=["deception", "strategic"], speech_patterns=["speaks in riddles"]),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    traitor2 = Agent(
        persona=Persona(
            agent_id="traitor2",
            name="Traitor Two",
            demographics=Demographics(age=25, occupation="Lawyer", background="A skilled liar"),
            personality_traits=PersonalityTraits(openness=0.5, conscientiousness=0.7, extraversion=0.4, agreeableness=0.2, neuroticism=0.6),
            communication_style=CommunicationStyle(tone="cold", tendencies=["manipulation", "planning"], speech_patterns=["speaks precisely"]),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )

    # Create faithful agents
    faithful1 = Agent(
        persona=Persona(
            agent_id="faithful1",
            name="Faithful One",
            demographics=Demographics(age=35, occupation="Teacher", background="A kind and observant person"),
            personality_traits=PersonalityTraits(openness=0.7, conscientiousness=0.8, extraversion=0.5, agreeableness=0.9, neuroticism=0.3),
            communication_style=CommunicationStyle(tone="warm", tendencies=["empathy", "observation"], speech_patterns=["speaks clearly"]),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )
    faithful2 = Agent(
        persona=Persona(
            agent_id="faithful2",
            name="Faithful Two",
            demographics=Demographics(age=40, occupation="Engineer", background="A logical thinker"),
            personality_traits=PersonalityTraits(openness=0.6, conscientiousness=0.9, extraversion=0.3, agreeableness=0.7, neuroticism=0.4),
            communication_style=CommunicationStyle(tone="analytical", tendencies=["reasoning", "evidence"], speech_patterns=["speaks methodically"]),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )

    return [traitor1, traitor2, faithful1, faithful2]


@pytest.mark.asyncio
async def test_tower_conversation_end_to_end(orchestrator, sample_session, mock_memory_managers):
    """Test complete Tower conversation flow."""
    # Create Tower conversation
    tower_conv = Conversation(
        conversation_id="tower_conv_1",
        conversation_type=ConversationType.TOWER,
        participants=["traitor1", "traitor2"],
        messages=[],
        status="active"
    )

    # Mock LLM responses
    orchestrator.llm_client.generate_with_context.side_effect = [
        "We need to eliminate someone tonight",
        "I agree, who should we target?",
        "Faithful One seems suspicious",
        "Good choice, let's do it",
        '{"target_name": "Faithful One", "reasoning": "They are observant and might detect us"}'
    ]

    game_state = {
        "day": 2,
        "phase": "tower",
        "alive_players": ["traitor1", "traitor2", "faithful1", "faithful2"]
    }

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=sample_session,
        conversation=tower_conv,
        rounds=2,
        game_state=game_state
    ):
        messages.append(msg)

    # Verify conversation structure
    assert len(messages) == 5  # 4 messages + 1 murder decision

    # Verify only traitors spoke
    speakers = [msg["speaker"] for msg in messages if "speaker" in msg]
    assert all(speaker in ["traitor1", "traitor2"] for speaker in speakers)
    assert "faithful1" not in speakers
    assert "faithful2" not in speakers

    # Verify murder decision
    murder_decision = messages[-1]
    assert murder_decision["type"] == "murder_decision"
    assert "victim_id" in murder_decision
    assert "victim_name" in murder_decision
    assert murder_decision["victim_name"] == "Faithful One"


@pytest.mark.asyncio
async def test_tower_conversation_with_dead_faithful_agent(orchestrator, sample_session, mock_memory_managers):
    """Test Tower conversation when a faithful agent is already dead."""
    # Kill one faithful agent
    sample_session[2].is_alive = False

    tower_conv = Conversation(
        conversation_id="tower_conv_2",
        conversation_type=ConversationType.TOWER,
        participants=["traitor1", "traitor2"],
        messages=[],
        status="active"
    )

    orchestrator.llm_client.generate_with_context.side_effect = [
        "Let's discuss strategy",
        "Who should we target?",
        "Faithful Two is still alive",
        "Let's target them instead",
        '{"target_name": "Faithful Two", "reasoning": "They are logical and dangerous"}'
    ]

    game_state = {
        "day": 3,
        "phase": "tower",
        "alive_players": ["traitor1", "traitor2", "faithful2"]
    }

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=sample_session,
        conversation=tower_conv,
        rounds=2,
        game_state=game_state
    ):
        messages.append(msg)

    # Verify murder target is alive faithful agent
    murder_decision = messages[-1]
    assert murder_decision["victim_name"] == "Faithful Two"


@pytest.mark.asyncio
async def test_tower_conversation_only_updates_traitor_stm(orchestrator, sample_session, mock_memory_managers):
    """Test that only traitors' STM is updated after Tower conversation."""
    tower_conv = Conversation(
        conversation_id="tower_conv_3",
        conversation_type=ConversationType.TOWER,
        participants=["traitor1", "traitor2"],
        messages=[],
        status="active"
    )

    orchestrator.llm_client.generate_with_context.side_effect = [
        "Strategy discussion",
        "Target selection",
        '{"target_name": "Faithful One", "reasoning": "Suspicious behavior"}'
    ]

    game_state = {
        "day": 2,
        "phase": "tower",
        "alive_players": ["traitor1", "traitor2", "faithful1", "faithful2"]
    }

    # Store initial STM sizes
    initial_stm = {agent.persona.agent_id: len(agent.stm) for agent in sample_session}

    async for _ in orchestrator.run_tower_conversation(
        agents=sample_session,
        conversation=tower_conv,
        rounds=1,
        game_state=game_state
    ):
        pass

    # Verify only traitors' STM increased
    assert len(sample_session[0].stm) > initial_stm["traitor1"]  # Traitor 1
    assert len(sample_session[1].stm) > initial_stm["traitor2"]  # Traitor 2
    assert len(sample_session[2].stm) == initial_stm["faithful1"]  # Faithful 1 unchanged
    assert len(sample_session[3].stm) == initial_stm["faithful2"]  # Faithful 2 unchanged


@pytest.mark.asyncio
async def test_tower_conversation_with_multiple_rounds(orchestrator, sample_session, mock_memory_managers):
    """Test Tower conversation with multiple discussion rounds."""
    tower_conv = Conversation(
        conversation_id="tower_conv_4",
        conversation_type=ConversationType.TOWER,
        participants=["traitor1", "traitor2"],
        messages=[],
        status="active"
    )

    # Mock responses for 3 rounds
    orchestrator.llm_client.generate_with_context.side_effect = [
        "Round 1 - Traitor 1",
        "Round 1 - Traitor 2",
        "Round 2 - Traitor 1",
        "Round 2 - Traitor 2",
        "Round 3 - Traitor 1",
        "Round 3 - Traitor 2",
        '{"target_name": "Faithful One", "reasoning": "Multiple rounds of discussion"}'
    ]

    game_state = {
        "day": 2,
        "phase": "tower",
        "alive_players": ["traitor1", "traitor2", "faithful1", "faithful2"]
    }

    messages = []
    async for msg in orchestrator.run_tower_conversation(
        agents=sample_session,
        conversation=tower_conv,
        rounds=3,
        game_state=game_state
    ):
        messages.append(msg)

    # Verify 3 rounds of conversation
    regular_messages = [msg for msg in messages if "speaker" in msg]
    assert len(regular_messages) == 6  # 3 rounds x 2 traitors

    # Verify round numbers
    round_numbers = [msg["round"] for msg in regular_messages]
    assert round_numbers.count(1) == 2
    assert round_numbers.count(2) == 2
    assert round_numbers.count(3) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
