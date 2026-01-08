"""Integration tests for sleep consolidation pipeline."""

import pytest
import asyncio
from datetime import datetime

from src.agents.sleep_consolidation_manager import SleepConsolidationManager
from src.agents.memory_manager import MemoryManager
from src.agents.episodic_memory_manager import EpisodicMemoryManager
from src.agents.semantic_memory_manager import SemanticMemoryManager
from src.llm.embedding_client import EmbeddingClient
from src.llm.openrouter_client import OpenRouterClient
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.memory import EpisodicMemory, SemanticMemory


@pytest.fixture
def test_persona():
    """Create a test persona."""
    return Persona(
        agent_id="integration_agent_1",
        name="Integration Agent",
        demographics=Demographics(
            age=30,
            occupation="Test Professional",
            background="An agent for integration testing"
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
            speech_patterns=["Clear language"]
        ),
        role=Role.FAITHFUL
    )


@pytest.fixture
def test_agent(test_persona):
    """Create a test agent with STM."""
    return Agent(
        persona=test_persona,
        is_alive=True,
        stm=[
            {
                "speaker": "agent_2",
                "content": "I think agent_3 is acting suspicious",
                "timestamp": "2024-01-01T10:00:00",
                "conversation_id": "conv_1"
            },
            {
                "speaker": "integration_agent_1",
                "content": "What makes you say that?",
                "timestamp": "2024-01-01T10:01:00",
                "conversation_id": "conv_1"
            },
            {
                "speaker": "agent_2",
                "content": "They've been quiet and avoiding eye contact",
                "timestamp": "2024-01-01T10:02:00",
                "conversation_id": "conv_1"
            }
        ]
    )


@pytest.fixture
def consolidation_manager():
    """Create a SleepConsolidationManager with real components."""
    manager = SleepConsolidationManager(
        max_retries=3,
        retry_delay=0.5,
        min_importance=0.5
    )
    return manager


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_consolidation_pipeline_with_mocks(consolidation_manager, test_agent):
    """Test full consolidation pipeline with mocked LLM."""
    from unittest.mock import AsyncMock, MagicMock, patch
    
    # Mock LLM responses
    extract_response = '''{
        "events": [
            {
                "type": "conversation",
                "description": "Discussion about agent_3's suspicious behavior",
                "participants": ["agent_2", "integration_agent_1"],
                "importance": 0.7
            }
        ]
    }'''
    
    summarize_response = '''{
        "summary": "Agent_2 pointed out agent_3's suspicious behavior, which made me concerned",
        "emotional_valence": -0.2,
        "suspicion_delta": {
            "agent_2": 0.1,
            "agent_3": 0.3
        }
    }'''
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = [extract_response, summarize_response]
        
        # Mock embedding client
        with patch.object(consolidation_manager.embedding_client, 'embed', new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.1] * 512
            
            # Mock episodic storage
            consolidation_manager.episodic_manager.store_memory = AsyncMock()
            
            # Run consolidation
            result = await consolidation_manager.consolidate_sleep(test_agent, day=1)
            
            # Verify result
            assert result["agent_id"] == "integration_agent_1"
            assert result["day"] == 1
            assert result["events_extracted"] == 1
            assert result["memories_created"] == 1
            assert result["semantic_updated"] == False
            assert result["stm_cleared"] == True
            assert result["error"] is None
            
            # Verify STM was cleared
            assert len(test_agent.stm) == 0
            
            # Verify LLM was called twice (extract + summarize)
            assert mock_generate.call_count == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_with_reflect_evolve(consolidation_manager, test_agent):
    """Test consolidation with Reflect-Evolve on even day."""
    from unittest.mock import AsyncMock, MagicMock, patch

    # Mock LLM responses
    extract_response = '''{
        "events": [
            {
                "type": "conversation",
                "description": "Important discussion",
                "participants": ["agent_2"],
                "importance": 0.8
            }
        ]
    }'''
    summarize_response = '''{
        "summary": "Important event",
        "emotional_valence": 0.0,
        "suspicion_delta": {}
    }'''
    reflect_response = '''{
        "updated_beliefs": {},
        "personality_drift": [],
        "strategic_insights": []
    }'''

    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = [extract_response, summarize_response, reflect_response]

        # Mock embedding client
        with patch.object(consolidation_manager.embedding_client, 'embed', new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.1] * 512

            # Mock episodic manager
            consolidation_manager.episodic_manager.store_memory = AsyncMock()
            consolidation_manager.episodic_manager.get_memories_by_day = MagicMock(return_value=[])

            # Mock semantic manager
            semantic = SemanticMemory(
                agent_id="integration_agent_1",
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
            consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=semantic)
            consolidation_manager.semantic_manager.update_beliefs = MagicMock(return_value=semantic)

            # Run consolidation on even day
            result = await consolidation_manager.consolidate_sleep(test_agent, day=2)

            # Verify Reflect-Evolve ran
            assert result["semantic_updated"] == True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_multiple_agents(consolidation_manager, test_agent):
    """Test consolidation for multiple agents."""
    from unittest.mock import AsyncMock, MagicMock, patch
    
    # Create second agent
    persona2 = Persona(
        agent_id="integration_agent_2",
        name="Integration Agent 2",
        demographics=Demographics(
            age=35,
            occupation="Test Professional 2",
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
        stm=[
            {
                "speaker": "agent_1",
                "content": "We need to eliminate agent_3 tonight",
                "timestamp": "2024-01-01T11:00:00",
                "conversation_id": "conv_2"
            }
        ]
    )
    
    # Mock LLM responses
    extract_response = '{"events": []}'
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = extract_response
        
        # Run batch consolidation
        results = await consolidation_manager.consolidate_sleep_batch([test_agent, agent2], day=1)
        
        # Verify both agents were processed
        assert len(results) == 2
        assert results[0]["agent_id"] == "integration_agent_1"
        assert results[1]["agent_id"] == "integration_agent_2"
        assert all(r["stm_cleared"] for r in results)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_over_multiple_days(consolidation_manager, test_agent):
    """Test consolidation over multiple days to verify semantic memory evolution."""
    from unittest.mock import AsyncMock, MagicMock, patch
    
    # Mock LLM responses
    extract_response = '{"events": []}'
    reflect_response = '''{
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
        "strategic_insights": ["Trust should be earned"]
    }'''
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = reflect_response
        
        # Mock episodic manager
        consolidation_manager.episodic_manager.get_memories_by_day = MagicMock(return_value=[])
        
        # Mock semantic manager
        semantic = SemanticMemory(
            agent_id="integration_agent_1",
            core_beliefs={},
            personality_drift={},
            strategic_insights=[],
            last_updated=0
        )
        consolidation_manager.semantic_manager.load_semantic_memory = MagicMock(return_value=semantic)
        consolidation_manager.semantic_manager.update_beliefs = MagicMock(return_value=semantic)
        
        # Consolidate over 3 days
        for day in [1, 2, 3]:
            # Reset STM
            test_agent.stm = [
                {
                    "speaker": "agent_2",
                    "content": f"Day {day} conversation",
                    "timestamp": f"2024-01-0{day}T10:00:00",
                    "conversation_id": f"conv_{day}"
                }
            ]
            
            result = await consolidation_manager.consolidate_sleep(test_agent, day=day)
            
            # Verify consolidation succeeded
            assert result["stm_cleared"] == True
            assert result["error"] is None
        
        # Verify Reflect-Evolve ran on day 2
        assert mock_generate.call_count >= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_error_recovery(consolidation_manager, test_agent):
    """Test that consolidation handles errors gracefully."""
    from unittest.mock import AsyncMock, MagicMock, patch
    
    # Mock LLM to fail then succeed
    extract_response = '{"events": []}'
    
    call_count = [0]
    
    async def mock_generate_with_failure(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise Exception("API Error")
        return extract_response
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = mock_generate_with_failure
        
        # Run consolidation
        result = await consolidation_manager.consolidate_sleep(test_agent, day=1)
        
        # Verify retry happened and consolidation succeeded
        assert result["stm_cleared"] == True
        assert result["error"] is None
        assert call_count[0] > 1  # Retry occurred


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_preserves_stm_on_failure(consolidation_manager, test_agent):
    """Test that STM is preserved when consolidation fails."""
    from unittest.mock import AsyncMock, MagicMock, patch
    
    # Mock LLM to always fail
    async def mock_generate_always_fails(*args, **kwargs):
        raise Exception("Persistent API Error")
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = mock_generate_always_fails
        
        # Store original STM
        original_stm = test_agent.stm.copy()
        
        # Run consolidation
        result = await consolidation_manager.consolidate_sleep(test_agent, day=1)
        
        # Verify STM was preserved
        assert result["stm_cleared"] == False
        assert result["error"] is not None
        assert test_agent.stm == original_stm


@pytest.mark.integration
def test_manager_integration_with_real_components(consolidation_manager):
    """Test that manager integrates with real components."""
    # Verify all components are initialized
    assert consolidation_manager.memory_manager is not None
    assert isinstance(consolidation_manager.memory_manager, MemoryManager)
    
    assert consolidation_manager.episodic_manager is not None
    assert isinstance(consolidation_manager.episodic_manager, EpisodicMemoryManager)
    
    assert consolidation_manager.semantic_manager is not None
    assert isinstance(consolidation_manager.semantic_manager, SemanticMemoryManager)
    
    assert consolidation_manager.embedding_client is not None
    assert isinstance(consolidation_manager.embedding_client, EmbeddingClient)
    
    assert consolidation_manager.llm_client is not None
    assert isinstance(consolidation_manager.llm_client, OpenRouterClient)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_consolidation_with_multiple_events(consolidation_manager, test_agent):
    """Test consolidation with multiple salient events."""
    from unittest.mock import AsyncMock, MagicMock, patch

    # Mock LLM response with multiple events
    extract_response = '''{
        "events": [
            {
                "type": "conversation",
                "description": "Agent_2 accused agent_3",
                "participants": ["agent_2", "agent_3"],
                "importance": 0.8
            },
            {
                "type": "conversation",
                "description": "Strategic discussion",
                "participants": ["agent_2", "integration_agent_1"],
                "importance": 0.7
            }
        ]
    }'''
    
    summarize_response = '''{
        "summary": "Important event",
        "emotional_valence": 0.0,
        "suspicion_delta": {}
    }'''
    
    # Mock LLM client
    with patch.object(consolidation_manager.llm_client, 'generate', new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = [extract_response, summarize_response, summarize_response]
        
        # Mock embedding client
        with patch.object(consolidation_manager.embedding_client, 'embed', new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.1] * 512
            
            # Mock episodic storage
            consolidation_manager.episodic_manager.store_memory = AsyncMock()
            
            # Run consolidation
            result = await consolidation_manager.consolidate_sleep(test_agent, day=1)
            
            # Verify both events were processed
            assert result["events_extracted"] == 2
            assert result["memories_created"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration"])
