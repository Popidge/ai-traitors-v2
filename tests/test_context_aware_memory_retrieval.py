"""Tests for context-aware memory retrieval."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.agents.memory_manager import MemoryManager
from src.models.memory import EpisodicMemory, SemanticMemory


@pytest.fixture
def memory_manager():
    """Create a MemoryManager for testing."""
    return MemoryManager()


@pytest.fixture
def sample_agent():
    """Create a sample agent for testing."""
    return Agent(
        persona=Persona(
            agent_id="agent1",
            name="Agent One",
            demographics=Demographics(
                age=30,
                occupation="Test Job",
                background="Test background"
            ),
            personality_traits=PersonalityTraits(
                openness=0.5,
                conscientiousness=0.5,
                extraversion=0.5,
                agreeableness=0.5,
                neuroticism=0.5
            ),
            communication_style=CommunicationStyle(
                tone="neutral",
                tendencies=["test tendency"],
                speech_patterns=["test pattern"]
            ),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_stm_only(memory_manager, sample_agent):
    """Test retrieving memories with only STM (no episodic/semantic)."""
    # Add some STM messages
    memory_manager.add_message(sample_agent, "agent2", "Hello there", "conv1")
    memory_manager.add_message(sample_agent, "agent3", "How are you?", "conv1")
    memory_manager.add_message(sample_agent, "agent1", "I'm good", "conv1")

    # Mock episodic and semantic managers to return empty
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve contextual memories
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test query",
                location="Round Table",
                participants=["agent1", "agent2", "agent3"]
            )

            # Verify STM is included
            assert "Recent conversations:" in result
            assert "agent2: Hello there" in result
            assert "agent3: How are you?" in result
            assert "agent1: I'm good" in result

            # Verify no episodic or semantic memories
            assert "Relevant past memories:" not in result
            assert "Your beliefs:" not in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_all_tiers(memory_manager, sample_agent):
    """Test retrieving memories with all three tiers (STM, episodic, semantic)."""
    # Add STM messages
    memory_manager.add_message(sample_agent, "agent2", "Hello", "conv1")

    # Mock episodic manager to return memories
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {
                    'day_number': 1,
                    'memory_type': 'conversation',
                    'summary': 'Discussed strategy with traitors',
                    'participants': ['traitor1', 'traitor2']
                }
            ])
            mock_episodic.close = MagicMock()

            # Mock semantic memory
            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=SemanticMemory(
                agent_id="agent1",
                core_beliefs={
                    'trustworthiness': {'agent2': 0.8, 'agent3': 0.3},
                    'role_suspicions': {
                        'agent2': {'is_suspicious': False, 'confidence': 0.0, 'evidence': []},
                        'agent3': {'is_suspicious': True, 'confidence': 0.7, 'evidence': ['suspicious behavior']}
                    }
                },
                personality_drift={},
                strategic_insights=['Agent3 seems nervous', 'Agent2 is trustworthy'],
                last_updated=1
            ))

            # Retrieve contextual memories
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="suspicious behavior",
                location="Round Table",
                participants=["agent1", "agent2", "agent3"]
            )

            # Verify all three tiers are included
            assert "Recent conversations:" in result
            assert "Relevant past memories:" in result
            assert "Your beliefs:" in result

            # Verify STM content
            assert "agent2: Hello" in result

            # Verify episodic content
            assert "Day 1 (conversation): Discussed strategy with traitors" in result

            # Verify semantic content
            assert "Trust levels:" in result
            assert "agent2: 0.80" in result
            assert "agent3: 0.30" in result
            assert "Role suspicions:" in result
            assert "agent3: suspicious (confidence: 0.70)" in result
            assert "Strategic insights:" in result
            assert "Agent3 seems nervous" in result
            assert "Agent2 is trustworthy" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_tower_location(memory_manager, sample_agent):
    """Test Tower location context is included."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with Tower location
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location="Tower",
                participants=["traitor1", "traitor2"]
            )

            # Verify Tower context is included
            assert "CONTEXT: You are in the Tower with your fellow traitors" in result
            assert "only traitors are in this room" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_breakfast_location(memory_manager, sample_agent):
    """Test Breakfast location context is included."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with Breakfast location
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location="Breakfast",
                participants=["agent1", "agent2", "agent3"]
            )

            # Verify Breakfast context is included
            assert "CONTEXT: You are at breakfast" in result
            assert "was found murdered last night" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_private_location(memory_manager, sample_agent):
    """Test Private Conversation location context is included."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with Private location
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location="Private Conversation",
                participants=["agent1", "agent2"]
            )

            # Verify Private context is included
            assert "CONTEXT: You are in a private conversation" in result
            assert "agent2" in result  # Other participant
            assert "only people in this room can hear you" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_round_table_location(memory_manager, sample_agent):
    """Test Round Table location context is included."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with Round Table location
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location="Round Table",
                participants=["agent1", "agent2", "agent3"]
            )

            # Verify Round Table context is included
            assert "CONTEXT: You are at the Round Table with all the other agents" in result
            assert "Everyone can hear what you say" in result or "You have full access to all your memories as you discuss with everyone" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_empty_query(memory_manager, sample_agent):
    """Test retrieval with empty query string."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with empty query
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="",
                location="Round Table",
                participants=["agent1"]
            )

            # Should still work without errors
            assert result is not None
            assert "CONTEXT:" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_no_location(memory_manager, sample_agent):
    """Test retrieval without location parameter."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve without location
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location=None,
                participants=["agent1"]
            )

            # Should still format memories
            assert result is not None
            # No location-specific context
            assert "CONTEXT:" not in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_no_participants(memory_manager, sample_agent):
    """Test retrieval without participants parameter."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve without participants
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                location="Round Table",
                participants=None
            )

            # Should still format memories
            assert result is not None
            assert "CONTEXT:" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_custom_top_k(memory_manager, sample_agent):
    """Test retrieval with different top_k values."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value

            # Test with top_k=1
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Memory 1', 'participants': []}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                top_k=1
            )

            # Should have only 1 episodic memory
            assert result.count("Day") == 1  # Only one "Day X" line

            # Test with top_k=3
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Memory 1', 'participants': []},
                {'day_number': 2, 'memory_type': 'conversation', 'summary': 'Memory 2', 'participants': []},
                {'day_number': 3, 'memory_type': 'conversation', 'summary': 'Memory 3', 'participants': []}
            ])

            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test",
                top_k=3
            )

            # Should have 3 episodic memories
            assert result.count("Day") == 3


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_empty_stm_with_episodic_and_semantic(memory_manager, sample_agent):
    """Test retrieval with empty STM but has episodic/semantic."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Past memory', 'participants': []}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=SemanticMemory(
                agent_id="agent1",
                core_beliefs={'trustworthiness': {'agent2': 0.5}},
                personality_drift={},
                strategic_insights=['Insight'],
                last_updated=1
            ))

            # Retrieve with empty STM
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test"
            )

            # Should not have STM section
            assert "Recent conversations:" not in result

            # Should have episodic and semantic
            assert "Relevant past memories:" in result
            assert "Your beliefs:" in result
            assert "Past memory" in result
            assert "Insight" in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_all_memory_tiers_empty(memory_manager, sample_agent):
    """Test retrieval with no memories at all."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with no memories
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test"
            )

            # Should return no memories message
            assert result == "No memories available."


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_with_no_semantic_memory(memory_manager, sample_agent):
    """Test retrieval with no semantic memory."""
    memory_manager.add_message(sample_agent, "agent2", "Hello", "conv1")

    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Past memory', 'participants': []}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve without semantic memory
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test"
            )

            # Should have STM and episodic
            assert "Recent conversations:" in result
            assert "Relevant past memories:" in result

            # Should not have semantic
            assert "Your beliefs:" not in result


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_episodic_without_participants(memory_manager, sample_agent):
    """Test episodic memory formatting without participants."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'observation', 'summary': 'Saw something', 'participants': []}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Retrieve with episodic memory without participants
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test"
            )

            # Should format without participants list
            assert "Day 1 (observation): Saw something" in result
            assert "(with" not in result  # No participants list


@pytest.mark.asyncio
async def test_retrieve_contextual_memories_semantic_without_suspicions(memory_manager, sample_agent):
    """Test semantic memory formatting without role suspicions."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=SemanticMemory(
                agent_id="agent1",
                core_beliefs={
                    'trustworthiness': {'agent2': 0.7},
                    'role_suspicions': {}  # Empty suspicions
                },
                personality_drift={},
                strategic_insights=['Trust agent2'],
                last_updated=1
            ))

            # Retrieve with semantic memory without suspicions
            result = await memory_manager.retrieve_contextual_memories(
                agent=sample_agent,
                query="test"
            )

            # Should have trust and insights
            assert "Trust levels:" in result
            assert "agent2: 0.70" in result
            assert "Strategic insights:" in result
            assert "Trust agent2" in result

            # Should not have role suspicions section
            assert "Role suspicions:" not in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
