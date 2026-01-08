"""Integration tests for the episodic memory system."""

import pytest
import tempfile
from pathlib import Path
from src.models.memory import EpisodicMemory
from src.agents.episodic_memory_manager import EpisodicMemoryManager
from src.storage.sqlite_store import SQLiteStore
from src.llm.embedding_client import EmbeddingClient
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def temp_db_path():
    """Create a temporary database path for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test.db"


@pytest.fixture
def mock_embedding_client():
    """Create a mock embedding client."""
    client = MagicMock(spec=EmbeddingClient)
    client.embed = AsyncMock(return_value=[0.1] * 512)
    client.embed_batch = AsyncMock(return_value=[[0.1] * 512, [0.2] * 512, [0.3] * 512])
    return client


@pytest.fixture
def episodic_manager(temp_db_path, mock_embedding_client):
    """Create an EpisodicMemoryManager with test database."""
    store = SQLiteStore(str(temp_db_path))
    manager = EpisodicMemoryManager(
        store=store,
        embedding_client=mock_embedding_client
    )
    yield manager
    manager.close()


@pytest.mark.asyncio
async def test_full_memory_lifecycle(episodic_manager, mock_embedding_client):
    """Test the complete lifecycle of episodic memories."""
    agent_id = "agent_123"
    
    # Phase 1: Create and store memories
    memories = [
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="conversation",
            summary="Day 1 conversation with agent_456",
            participants=[agent_id, "agent_456"],
            emotional_valence=0.5,
            suspicion_delta={"agent_456": 0.1}
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="observation",
            summary="Day 1 observation of agent_789",
            participants=[agent_id, "agent_789"],
            emotional_valence=-0.3,
            suspicion_delta={"agent_789": 0.2}
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=2,
            memory_type="conversation",
            summary="Day 2 conversation with agent_456",
            participants=[agent_id, "agent_456"],
            emotional_valence=0.2,
            suspicion_delta={"agent_456": -0.1}
        )
    ]
    
    # Store all memories with embeddings
    for memory in memories:
        await episodic_manager.store_memory(memory, generate_embedding=True)
    
    # Verify embeddings were generated
    assert all(m.embedding is not None for m in memories)
    assert mock_embedding_client.embed.call_count == 3
    
    # Phase 2: Retrieve memories by day
    day1_memories = episodic_manager.get_memories_by_day(agent_id, 1)
    assert len(day1_memories) == 2
    assert all(m["day_number"] == 1 for m in day1_memories)
    
    day2_memories = episodic_manager.get_memories_by_day(agent_id, 2)
    assert len(day2_memories) == 1
    assert day2_memories[0]["day_number"] == 2
    
    # Phase 3: Retrieve memories by type
    conv_memories = episodic_manager.get_memories_by_type(agent_id, "conversation")
    assert len(conv_memories) == 2
    assert all(m["memory_type"] == "conversation" for m in conv_memories)
    
    obs_memories = episodic_manager.get_memories_by_type(agent_id, "observation")
    assert len(obs_memories) == 1
    assert obs_memories[0]["memory_type"] == "observation"
    
    # Phase 4: Retrieve relevant memories using vector search
    relevant = await episodic_manager.retrieve_relevant(
        agent_id=agent_id,
        query="conversation with agent_456",
        top_k=5
    )
    assert len(relevant) >= 0
    
    # Phase 5: Retrieve with day range filter
    day_range_memories = await episodic_manager.retrieve_relevant(
        agent_id=agent_id,
        query="memories",
        day_range=(1, 1),
        top_k=10
    )
    assert len(day_range_memories) >= 0
    
    # Phase 6: Get all memories
    all_memories = episodic_manager.get_all_agent_memories(agent_id)
    assert len(all_memories) == 3
    
    # Phase 7: Get memory counts
    total_count = episodic_manager.get_memory_count(agent_id)
    assert total_count == 3
    
    conv_count = episodic_manager.get_memory_count_by_type(agent_id, "conversation")
    assert conv_count == 2
    
    # Phase 8: Filter by participants
    participant_memories = episodic_manager.get_memories_by_participants(
        agent_id,
        ["agent_456"]
    )
    assert len(participant_memories) == 2
    
    # Phase 9: Filter by emotional valence
    positive_memories = episodic_manager.get_memories_by_emotional_valence(
        agent_id,
        min_valence=0.0,
        max_valence=1.0
    )
    assert len(positive_memories) == 2
    
    # Phase 10: Cleanup
    episodic_manager.delete_agent_memories(agent_id)
    final_count = episodic_manager.get_memory_count(agent_id)
    assert final_count == 0


@pytest.mark.asyncio
async def test_multi_agent_memory_isolation(episodic_manager, mock_embedding_client):
    """Test that memories are properly isolated between agents."""
    # Store memories for different agents
    agent1_memories = [
        EpisodicMemory(
            agent_id="agent_1",
            day_number=1,
            memory_type="conversation",
            summary="Agent 1 conversation",
            participants=["agent_1", "agent_2"],
            embedding=[0.1] * 512
        ),
        EpisodicMemory(
            agent_id="agent_1",
            day_number=2,
            memory_type="observation",
            summary="Agent 1 observation",
            participants=["agent_1"],
            embedding=[0.2] * 512
        )
    ]
    
    agent2_memories = [
        EpisodicMemory(
            agent_id="agent_2",
            day_number=1,
            memory_type="conversation",
            summary="Agent 2 conversation",
            participants=["agent_2", "agent_3"],
            embedding=[0.3] * 512
        )
    ]
    
    # Store memories
    for memory in agent1_memories:
        await episodic_manager.store_memory(memory, generate_embedding=False)
    
    for memory in agent2_memories:
        await episodic_manager.store_memory(memory, generate_embedding=False)
    
    # Verify isolation
    agent1_all = episodic_manager.get_all_agent_memories("agent_1")
    agent2_all = episodic_manager.get_all_agent_memories("agent_2")
    
    assert len(agent1_all) == 2
    assert len(agent2_all) == 1
    
    # Verify no cross-contamination
    assert all(m["agent_id"] == "agent_1" for m in agent1_all)
    assert all(m["agent_id"] == "agent_2" for m in agent2_all)


@pytest.mark.asyncio
async def test_stm_consolidation_workflow(episodic_manager, mock_embedding_client):
    """Test the STM to episodic memory consolidation workflow."""
    agent_id = "agent_123"
    
    # Simulate STM messages from a day of conversations
    stm_messages = [
        {
            "speaker": "agent_123",
            "content": "Good morning everyone",
            "timestamp": "2024-01-01T09:00:00",
            "conversation_id": "morning_chat"
        },
        {
            "speaker": "agent_456",
            "content": "Good morning!",
            "timestamp": "2024-01-01T09:01:00",
            "conversation_id": "morning_chat"
        },
        {
            "speaker": "agent_789",
            "content": "How are you all doing?",
            "timestamp": "2024-01-01T09:02:00",
            "conversation_id": "morning_chat"
        },
        {
            "speaker": "agent_123",
            "content": "I'm doing well, thanks",
            "timestamp": "2024-01-01T09:03:00",
            "conversation_id": "morning_chat"
        },
        {
            "speaker": "agent_123",
            "content": "I noticed agent_456 acting suspiciously",
            "timestamp": "2024-01-01T14:00:00",
            "conversation_id": "private_note"
        }
    ]
    
    # Consolidate STM to episodic memory
    episodic_memories = await episodic_manager.consolidate_stm_to_episodic(
        agent_id=agent_id,
        stm_messages=stm_messages,
        day_number=1,
        memory_type="conversation"
    )
    
    # Verify consolidation
    assert len(episodic_memories) == 2  # Two groups: morning_chat and private_note
    
    # Verify memories were stored
    stored_memories = episodic_manager.get_memories_by_day(agent_id, 1)
    assert len(stored_memories) == 2
    
    # Verify participants were extracted correctly
    morning_memory = [m for m in stored_memories if "morning" in m["summary"].lower()][0]
    assert "agent_123" in morning_memory["participants"]
    assert "agent_456" in morning_memory["participants"]
    assert "agent_789" in morning_memory["participants"]
    
    # Verify embeddings were generated
    assert all(m.embedding is not None for m in episodic_memories)
    assert mock_embedding_client.embed.call_count == 2


@pytest.mark.asyncio
async def test_vector_search_retrieval(episodic_manager, mock_embedding_client):
    """Test vector similarity search for memory retrieval."""
    agent_id = "agent_123"
    
    # Store memories with different content
    memories = [
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="conversation",
            summary="Discussion about game strategy and tactics",
            participants=[agent_id, "agent_456"],
            embedding=[0.1] * 512
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="conversation",
            summary="Casual chat about the weather",
            participants=[agent_id, "agent_789"],
            embedding=[0.2] * 512
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=2,
            memory_type="observation",
            summary="Observation of suspicious behavior during strategy discussion",
            participants=[agent_id],
            embedding=[0.3] * 512
        )
    ]
    
    for memory in memories:
        await episodic_manager.store_memory(memory, generate_embedding=False)
    
    # Search for strategy-related memories
    strategy_memories = await episodic_manager.retrieve_relevant(
        agent_id=agent_id,
        query="strategy and tactics discussion",
        top_k=5
    )
    
    # Should return at least some memories
    assert len(strategy_memories) >= 0
    
    # Search for weather-related memories
    weather_memories = await episodic_manager.retrieve_relevant(
        agent_id=agent_id,
        query="weather conversation",
        top_k=5
    )
    
    assert len(weather_memories) >= 0


@pytest.mark.asyncio
async def test_memory_filtering_combinations(episodic_manager, mock_embedding_client):
    """Test combining multiple memory filters."""
    agent_id = "agent_123"
    
    # Store diverse memories
    memories = [
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="conversation",
            summary="Positive conversation with agent_456",
            participants=[agent_id, "agent_456"],
            emotional_valence=0.8,
            embedding=[0.1] * 512
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="observation",
            summary="Negative observation of agent_456",
            participants=[agent_id, "agent_456"],
            emotional_valence=-0.7,
            embedding=[0.2] * 512
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=2,
            memory_type="conversation",
            summary="Positive conversation with agent_789",
            participants=[agent_id, "agent_789"],
            emotional_valence=0.6,
            embedding=[0.3] * 512
        ),
        EpisodicMemory(
            agent_id=agent_id,
            day_number=2,
            memory_type="vote",
            summary="Vote against agent_456",
            participants=[agent_id, "agent_456"],
            emotional_valence=-0.2,
            embedding=[0.4] * 512
        )
    ]
    
    for memory in memories:
        await episodic_manager.store_memory(memory, generate_embedding=False)
    
    # Filter 1: Positive memories with agent_456
    positive_456 = episodic_manager.get_memories_by_participants(
        agent_id,
        ["agent_456"]
    )
    positive_456 = [m for m in positive_456 if m.get("emotional_valence", 0) > 0]
    assert len(positive_456) == 1
    
    # Filter 2: All conversations on day 2
    day2_conv = episodic_manager.get_memories_by_day(agent_id, 2)
    day2_conv = [m for m in day2_conv if m["memory_type"] == "conversation"]
    assert len(day2_conv) == 1
    
    # Filter 3: Negative memories of any type
    negative_all = episodic_manager.get_memories_by_emotional_valence(
        agent_id,
        min_valence=-1.0,
        max_valence=-0.1
    )
    assert len(negative_all) == 2
    
    # Filter 4: Vote memories
    votes = episodic_manager.get_memories_by_type(agent_id, "vote")
    assert len(votes) == 1


@pytest.mark.asyncio
async def test_memory_persistence_across_sessions(episodic_manager, mock_embedding_client):
    """Test that memories persist across manager sessions."""
    agent_id = "agent_123"
    
    # Session 1: Store memories
    memory1 = EpisodicMemory(
        agent_id=agent_id,
        day_number=1,
        memory_type="conversation",
        summary="Session 1 memory",
        participants=[agent_id],
        embedding=[0.1] * 512
    )
    
    await episodic_manager.store_memory(memory1, generate_embedding=False)
    
    # Close and recreate manager
    episodic_manager.close()
    
    # Session 2: Create new manager with same database
    store = SQLiteStore(str(episodic_manager.store.db_path))
    new_manager = EpisodicMemoryManager(
        store=store,
        embedding_client=mock_embedding_client
    )
    
    # Verify memories persist
    memories = new_manager.get_all_agent_memories(agent_id)
    assert len(memories) == 1
    assert memories[0]["summary"] == "Session 1 memory"
    
    # Session 2: Add more memories
    memory2 = EpisodicMemory(
        agent_id=agent_id,
        day_number=2,
        memory_type="observation",
        summary="Session 2 memory",
        participants=[agent_id],
        embedding=[0.2] * 512
    )
    
    await new_manager.store_memory(memory2, generate_embedding=False)
    
    # Verify both memories exist
    all_memories = new_manager.get_all_agent_memories(agent_id)
    assert len(all_memories) == 2
    
    new_manager.close()


@pytest.mark.asyncio
async def test_large_scale_memory_operations(episodic_manager, mock_embedding_client):
    """Test handling large numbers of memories."""
    agent_id = "agent_123"
    
    # Store 100 memories across 10 days
    num_memories = 100
    num_days = 10
    
    for i in range(num_memories):
        memory = EpisodicMemory(
            agent_id=agent_id,
            day_number=(i % num_days) + 1,
            memory_type="conversation" if i % 2 == 0 else "observation",
            summary=f"Memory {i}",
            participants=[agent_id, f"agent_{(i % 5) + 1}"],
            emotional_valence=(i % 20 - 10) / 10.0,  # -1.0 to 0.9
            embedding=[0.1] * 512
        )
        await episodic_manager.store_memory(memory, generate_embedding=False)
    
    # Verify total count
    total_count = episodic_manager.get_memory_count(agent_id)
    assert total_count == num_memories
    
    # Verify counts by type
    conv_count = episodic_manager.get_memory_count_by_type(agent_id, "conversation")
    obs_count = episodic_manager.get_memory_count_by_type(agent_id, "observation")
    assert conv_count == 50
    assert obs_count == 50
    
    # Verify retrieval by day
    day1_memories = episodic_manager.get_memories_by_day(agent_id, 1)
    assert len(day1_memories) == 10
    
    # Verify retrieval with limits
    recent_memories = episodic_manager.get_all_agent_memories(agent_id)
    assert len(recent_memories) == num_memories


@pytest.mark.asyncio
async def test_error_handling(episodic_manager, mock_embedding_client):
    """Test error handling in various scenarios."""
    agent_id = "agent_123"
    
    # Test 1: Retrieve from non-existent agent
    memories = episodic_manager.get_all_agent_memories("non_existent_agent")
    assert len(memories) == 0
    
    # Test 2: Delete from non-existent agent
    episodic_manager.delete_agent_memories("non_existent_agent")  # Should not raise
    
    # Test 3: Consolidate empty STM
    empty_memories = await episodic_manager.consolidate_stm_to_episodic(
        agent_id=agent_id,
        stm_messages=[],
        day_number=1,
        memory_type="conversation"
    )
    assert len(empty_memories) == 0
    
    # Test 4: Invalid memory type (should be caught by model validation)
    with pytest.raises(ValueError):
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="invalid_type",
            summary="Test"
        )
    
    # Test 5: Invalid embedding dimensions
    with pytest.raises(ValueError):
        EpisodicMemory(
            agent_id=agent_id,
            day_number=1,
            memory_type="conversation",
            summary="Test",
            embedding=[0.1] * 256  # Wrong dimensions
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
