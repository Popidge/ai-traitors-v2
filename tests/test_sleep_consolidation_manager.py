"""Test SleepConsolidationManager functionality."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime

from src.agents.sleep_consolidation_manager import SleepConsolidationManager
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.memory import EpisodicMemory, SemanticMemory


@pytest.fixture
def mock_persona():
    """Create a mock persona for testing."""
    return Persona(
        agent_id="test_agent_1",
        name="Test Agent",
        demographics=Demographics(
            age=35,
            occupation="Test Occupation",
            background="A test agent for unit testing"
        ),
        personality_traits=PersonalityTraits(
            openness=0.7,
            conscientiousness=0.6,
            extraversion=0.5,
            agreeableness=0.8,
            neuroticism=0.4
        ),
        communication_style=CommunicationStyle(
            tone="Friendly",
            tendencies=["Direct", "Empathetic"],
            speech_patterns=["Uses clear language"]
        ),
        role=Role.FAITHFUL
    )


@pytest.fixture
def mock_agent(mock_persona):
    """Create a mock agent for testing."""
    return Agent(
        persona=mock_persona,
        is_alive=True,
        stm=[
            {
                "speaker": "test_agent_2",
                "content": "I think we should vote for agent_3 today",
                "timestamp": "2024-01-01T10:00:00",
                "conversation_id": "conv_1"
            },
            {
                "speaker": "test_agent_1",
                "content": "I agree, they've been acting suspicious",
                "timestamp": "2024-01-01T10:01:00",
                "conversation_id": "conv_1"
            }
        ]
    )


@pytest.fixture
def consolidation_manager():
    """Create a SleepConsolidationManager with mocked dependencies."""
    manager = SleepConsolidationManager(
        max_retries=2,
        retry_delay=0.1,
        min_importance=0.5
    )
    
    # Mock dependencies
    manager.memory_manager = MagicMock()
    manager.episodic_manager = MagicMock()
    manager.semantic_manager = MagicMock()
    manager.embedding_client = MagicMock()
    manager.llm_client = MagicMock()
    
    return manager


@pytest.mark.asyncio
async def test_extract_salient_events_success(consolidation_manager, mock_persona):
    """Test successful extraction of salient events from STM."""
    stm = [
        {
            "speaker": "agent_2",
            "content": "Important accusation against agent_3",
            "timestamp": "2024-01-01T10:00:00",
            "conversation_id": "conv_1"
        }
    ]
    
    # Mock LLM response
    mock_response = '''{
        "events": [
            {
                "type": "accusation",
                "description": "Agent_2 accused agent_3 of being a traitor",
                "participants": ["agent_2", "agent_3"],
                "importance": 0.8
            }
        ]
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Extract events
    events = await consolidation_manager.extract_salient_events(stm, mock_persona)
    
    # Verify
    assert len(events) == 1
    assert events[0]["type"] == "accusation"
    assert events[0]["importance"] == 0.8
    assert "agent_2" in events[0]["participants"]
    assert "agent_3" in events[0]["participants"]
    consolidation_manager.llm_client.generate.assert_called_once()


@pytest.mark.asyncio
async def test_extract_salient_events_filters_by_importance(consolidation_manager, mock_persona):
    """Test that events below importance threshold are filtered out."""
    stm = [
        {
            "speaker": "agent_2",
            "content": "Some conversation",
            "timestamp": "2024-01-01T10:00:00",
            "conversation_id": "conv_1"
        }
    ]
    
    # Mock LLM response with low importance event
    mock_response = '''{
        "events": [
            {
                "type": "conversation",
                "description": "Small talk about weather",
                "participants": ["agent_2"],
                "importance": 0.3
            }
        ]
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Extract events
    events = await consolidation_manager.extract_salient_events(stm, mock_persona)
    
    # Verify low importance event is filtered out
    assert len(events) == 0


@pytest.mark.asyncio
async def test_extract_salient_events_empty_stm(consolidation_manager, mock_persona):
    """Test extraction with empty STM."""
    events = await consolidation_manager.extract_salient_events([], mock_persona)
    
    # Verify
    assert events == []
    consolidation_manager.llm_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_extract_salient_events_llm_failure_with_retry(consolidation_manager, mock_persona):
    """Test that LLM failure triggers retry."""
    stm = [{"speaker": "agent_2", "content": "Test", "timestamp": "2024-01-01T10:00:00"}]
    
    # Mock LLM to fail first time, succeed second
    mock_response = '{"events": []}'
    consolidation_manager.llm_client.generate = AsyncMock(
        side_effect=[Exception("API Error"), mock_response]
    )
    
    # Extract events
    events = await consolidation_manager.extract_salient_events(stm, mock_persona)
    
    # Verify retry happened
    assert consolidation_manager.llm_client.generate.call_count == 2
    assert events == []


@pytest.mark.asyncio
async def test_summarize_event_success(consolidation_manager, mock_persona):
    """Test successful event summarization."""
    event = {
        "type": "accusation",
        "description": "Agent_2 accused agent_3",
        "participants": ["agent_2", "agent_3"],
        "importance": 0.8
    }
    
    # Mock LLM response
    mock_response = '''{
        "summary": "I felt shocked when agent_2 accused agent_3 of being a traitor",
        "emotional_valence": -0.3,
        "suspicion_delta": {
            "agent_2": 0.2,
            "agent_3": 0.1
        }
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Summarize event
    summary_data = await consolidation_manager.summarize_event(event, mock_persona)
    
    # Verify
    assert summary_data["summary"] == "I felt shocked when agent_2 accused agent_3 of being a traitor"
    assert summary_data["emotional_valence"] == -0.3
    assert "agent_2" in summary_data["suspicion_delta"]
    assert summary_data["suspicion_delta"]["agent_2"] == 0.2
    consolidation_manager.llm_client.generate.assert_called_once()


@pytest.mark.asyncio
async def test_summarize_event_fallback_on_failure(consolidation_manager, mock_persona):
    """Test that summarization falls back to simple description on LLM failure."""
    event = {
        "type": "conversation",
        "description": "We discussed strategy",
        "participants": ["agent_2"],
        "importance": 0.7
    }
    
    # Mock LLM to fail
    consolidation_manager.llm_client.generate = AsyncMock(
        side_effect=Exception("API Error")
    )
    
    # Summarize event
    summary_data = await consolidation_manager.summarize_event(event, mock_persona)
    
    # Verify fallback
    assert summary_data["summary"] == "We discussed strategy"
    assert summary_data["emotional_valence"] == 0.0
    assert summary_data["suspicion_delta"] == {}


@pytest.mark.asyncio
async def test_reflect_evolve_success(consolidation_manager, mock_agent):
    """Test successful Reflect-Evolve process."""
    # Mock semantic memory
    semantic = SemanticMemory(
        agent_id="test_agent_1",
        core_beliefs={
            "trustworthiness": {"agent_2": 0.5},
            "role_suspicions": {}
        },
        personality_drift={},
        strategic_insights=[],
        last_updated=0
    )
    
    consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=semantic)
    consolidation_manager.semantic_manager.update_beliefs = MagicMock(return_value=semantic)
    consolidation_manager.semantic_manager.record_personality_drift = MagicMock()
    consolidation_manager.semantic_manager.add_strategic_insight = MagicMock()
    
    # Mock recent episodes
    recent_episodes = [
        EpisodicMemory(
            agent_id="test_agent_1",
            day_number=1,
            memory_type="conversation",
            summary="Test memory",
            participants=["agent_2"],
            emotional_valence=0.5,
            suspicion_delta=None
        )
    ]
    
    # Mock LLM response
    mock_response = '''{
        "updated_beliefs": {
            "trustworthiness": {
                "agent_2": 0.7
            }
        },
        "personality_drift": [
            {
                "axis": "neuroticism",
                "value": 0.5,
                "trigger": "Suspicious behavior observed"
            }
        ],
        "strategic_insights": [
            "Agent_2 may be trustworthy",
            "Trust should be earned over time"
        ]
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Run Reflect-Evolve
    result = await consolidation_manager.reflect_evolve(mock_agent, recent_episodes)
    
    # Verify
    assert result.agent_id == "test_agent_1"
    consolidation_manager.semantic_manager.update_beliefs.assert_called_once()
    consolidation_manager.semantic_manager.record_personality_drift.assert_called_once()
    assert consolidation_manager.semantic_manager.add_strategic_insight.call_count == 2


@pytest.mark.asyncio
async def test_reflect_evolve_initializes_semantic_memory(consolidation_manager, mock_agent):
    """Test that Reflect-Evolve initializes semantic memory if it doesn't exist."""
    # Create expected semantic memory
    expected_semantic = SemanticMemory(
        agent_id="test_agent_1",
        core_beliefs={},
        personality_drift={},
        strategic_insights=[],
        last_updated=2
    )
    
    # Mock semantic memory as None initially, then return the updated version
    consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=None)
    consolidation_manager.semantic_manager.update_beliefs = MagicMock(return_value=expected_semantic)
    
    # Mock recent episodes
    recent_episodes = []
    
    # Mock LLM response
    mock_response = '''{
        "updated_beliefs": {},
        "personality_drift": [],
        "strategic_insights": []
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Run Reflect-Evolve
    result = await consolidation_manager.reflect_evolve(mock_agent, recent_episodes)
    
    # Verify semantic memory was created and returned
    assert result is not None
    assert isinstance(result, SemanticMemory)
    assert result.agent_id == "test_agent_1"
    consolidation_manager.semantic_manager.update_beliefs.assert_called_once()


@pytest.mark.asyncio
async def test_consolidate_sleep_success(consolidation_manager, mock_agent):
    """Test successful sleep consolidation pipeline."""
    # Mock extract_salient_events
    events = [
        {
            "type": "conversation",
            "description": "Agent_2 accused agent_3",
            "participants": ["agent_2", "agent_3"],
            "importance": 0.8
        }
    ]
    consolidation_manager.extract_salient_events = AsyncMock(return_value=events)
    
    # Mock summarize_event
    summary_data = {
        "summary": "I felt shocked by the accusation",
        "emotional_valence": -0.3,
        "suspicion_delta": {}
    }
    consolidation_manager.summarize_event = AsyncMock(return_value=summary_data)
    
    # Mock episodic storage
    consolidation_manager.episodic_manager.store_memory = AsyncMock()
    
    # Mock semantic manager
    consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=None)
    consolidation_manager.semantic_manager.update_beliefs = MagicMock()
    consolidation_manager.semantic_manager.record_personality_drift = MagicMock()
    consolidation_manager.semantic_manager.add_strategic_insight = MagicMock()
    
    # Run consolidation (odd day, no Reflect-Evolve)
    result = await consolidation_manager.consolidate_sleep(mock_agent, day=1)
    
    # Verify
    assert result["agent_id"] == "test_agent_1"
    assert result["day"] == 1
    assert result["events_extracted"] == 1
    assert result["memories_created"] == 1
    assert result["semantic_updated"] == False
    assert result["stm_cleared"] == True
    assert result["error"] is None
    assert len(mock_agent.stm) == 0  # STM cleared


@pytest.mark.asyncio
async def test_consolidate_sleep_with_reflect_evolve(consolidation_manager, mock_agent):
    """Test consolidation with Reflect-Evolve on even day."""
    # Mock extract_salient_events
    events = [
        {
            "type": "conversation",
            "description": "Important discussion",
            "participants": ["agent_2"],
            "importance": 0.7
        }
    ]
    consolidation_manager.extract_salient_events = AsyncMock(return_value=events)
    
    # Mock summarize_event
    summary_data = {
        "summary": "We had a meaningful conversation",
        "emotional_valence": 0.5,
        "suspicion_delta": {}
    }
    consolidation_manager.summarize_event = AsyncMock(return_value=summary_data)
    
    # Mock episodic storage
    consolidation_manager.episodic_manager.store_memory = AsyncMock()
    consolidation_manager.episodic_manager.get_memories_by_day = MagicMock(return_value=[])
    
    # Mock semantic manager
    semantic = SemanticMemory(
        agent_id="test_agent_1",
        core_beliefs={},
        personality_drift={},
        strategic_insights=[],
        last_updated=0
    )
    consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=semantic)
    consolidation_manager.semantic_manager.update_beliefs = MagicMock(return_value=semantic)
    
    # Mock LLM for Reflect-Evolve
    mock_response = '''{
        "updated_beliefs": {},
        "personality_drift": [],
        "strategic_insights": ["New insight"]
    }'''
    
    consolidation_manager.llm_client.generate = AsyncMock(return_value=mock_response)
    
    # Run consolidation (even day, with Reflect-Evolve)
    result = await consolidation_manager.consolidate_sleep(mock_agent, day=2)
    
    # Verify Reflect-Evolve ran and STM was cleared
    assert result["semantic_updated"] == True
    assert result["stm_cleared"] == True
    assert len(mock_agent.stm) == 0

@pytest.mark.asyncio
async def test_consolidate_sleep_empty_stm(consolidation_manager, mock_agent):
    """Test consolidation with empty STM."""
    # Clear STM
    mock_agent.stm = []
    
    # Run consolidation
    result = await consolidation_manager.consolidate_sleep(mock_agent, day=1)
    
    # Verify
    assert result["events_extracted"] == 0
    assert result["memories_created"] == 0
    assert result["semantic_updated"] == False
    assert result["stm_cleared"] == True
    assert result["error"] is None


@pytest.mark.asyncio
async def test_consolidate_sleep_no_salient_events(consolidation_manager, mock_agent):
    """Test consolidation when no salient events are found."""
    # Mock extract_salient_events to return empty list
    consolidation_manager.extract_salient_events = AsyncMock(return_value=[])
    
    # Run consolidation
    result = await consolidation_manager.consolidate_sleep(mock_agent, day=1)
    
    # Verify
    assert result["events_extracted"] == 0
    assert result["memories_created"] == 0
    assert result["stm_cleared"] == True


@pytest.mark.asyncio
async def test_consolidate_sleep_with_error(consolidation_manager, mock_agent):
    """Test consolidation with error handling."""
    # Mock extract_salient_events to raise error
    consolidation_manager.extract_salient_events = AsyncMock(
        side_effect=Exception("LLM API Error")
    )
    
    # Run consolidation
    result = await consolidation_manager.consolidate_sleep(mock_agent, day=1)
    
    # Verify error handling
    assert result["error"] is not None
    assert result["stm_cleared"] == False  # STM not cleared on error
    assert len(mock_agent.stm) > 0  # STM preserved


@pytest.mark.asyncio
async def test_consolidate_sleep_batch(consolidation_manager, mock_agent):
    """Test batch consolidation for multiple agents."""
    # Create second agent
    persona2 = Persona(
        agent_id="test_agent_2",
        name="Test Agent 2",
        demographics=Demographics(
            age=40,
            occupation="Test Occupation 2",
            background="Another test agent"
        ),
        personality_traits=PersonalityTraits(
            openness=0.6,
            conscientiousness=0.7,
            extraversion=0.4,
            agreeableness=0.9,
            neuroticism=0.3
        ),
        communication_style=CommunicationStyle(
            tone="Formal",
            tendencies=["Analytical"],
            speech_patterns=["Precise language"]
        ),
        role=Role.TRAITOR
    )
    
    agent2 = Agent(
        persona=persona2,
        is_alive=True,
        stm=[{"speaker": "agent_1", "content": "Test", "timestamp": "2024-01-01T10:00:00"}]
    )
    
    # Mock consolidation for both agents
    consolidation_manager.consolidate_sleep = AsyncMock(side_effect=[
        {"agent_id": "test_agent_1", "day": 1, "events_extracted": 1, "memories_created": 1, "semantic_updated": False, "stm_cleared": True, "error": None},
        {"agent_id": "test_agent_2", "day": 1, "events_extracted": 1, "memories_created": 1, "semantic_updated": False, "stm_cleared": True, "error": None}
    ])
    
    # Run batch consolidation
    results = await consolidation_manager.consolidate_sleep_batch([mock_agent, agent2], day=1)
    
    # Verify
    assert len(results) == 2
    assert results[0]["agent_id"] == "test_agent_1"
    assert results[1]["agent_id"] == "test_agent_2"
    assert consolidation_manager.consolidate_sleep.call_count == 2


@pytest.mark.asyncio
async def test_consolidate_sleep_batch_with_exception(consolidation_manager, mock_agent):
    """Test batch consolidation with one agent failing."""
    # Mock consolidation to raise exception for second agent
    consolidation_manager.consolidate_sleep = AsyncMock(side_effect=[
        {"agent_id": "test_agent_1", "day": 1, "events_extracted": 1, "memories_created": 1, "semantic_updated": False, "stm_cleared": True, "error": None},
        Exception("API Error")
    ])
    
    # Run batch consolidation
    results = await consolidation_manager.consolidate_sleep_batch([mock_agent], day=1)
    
    # Verify error is captured
    assert len(results) == 1
    assert results[0]["agent_id"] == "test_agent_1"


def test_manager_initialization():
    """Test SleepConsolidationManager initialization."""
    manager = SleepConsolidationManager(
        reflect_evolve_interval=3,
        max_retries=5,
        retry_delay=2.0,
        min_importance=0.6
    )
    
    assert manager.reflect_evolve_interval == 3
    assert manager.max_retries == 5
    assert manager.retry_delay == 2.0
    assert manager.min_importance == 0.6
    assert manager.memory_manager is not None
    assert manager.episodic_manager is not None
    assert manager.semantic_manager is not None
    assert manager.embedding_client is not None
    assert manager.llm_client is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
