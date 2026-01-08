"""Test EpisodicMemory model validation and functionality."""

import pytest
from datetime import datetime
from src.models.memory import EpisodicMemory


def test_episodic_memory_creation():
    """Test creating a valid EpisodicMemory."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test conversation summary",
        participants=["agent_123", "agent_456"],
        emotional_valence=0.5,
        suspicion_delta={"agent_456": 0.1},
        embedding=[0.1] * 512
    )
    
    assert memory.agent_id == "agent_123"
    assert memory.day_number == 1
    assert memory.memory_type == "conversation"
    assert memory.summary == "Test conversation summary"
    assert memory.participants == ["agent_123", "agent_456"]
    assert memory.emotional_valence == 0.5
    assert memory.suspicion_delta == {"agent_456": 0.1}
    assert len(memory.embedding) == 512
    assert isinstance(memory.memory_id, str)
    assert isinstance(memory.created_at, datetime)


def test_episodic_memory_defaults():
    """Test EpisodicMemory with default values."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="observation",
        summary="Test observation"
    )
    
    assert memory.memory_id is not None
    assert memory.participants == []
    assert memory.emotional_valence is None
    assert memory.suspicion_delta is None
    assert memory.embedding is None
    assert isinstance(memory.created_at, datetime)


def test_valid_memory_types():
    """Test that all valid memory types are accepted."""
    valid_types = ["conversation", "observation", "murder", "vote"]
    
    for memory_type in valid_types:
        memory = EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type=memory_type,
            summary=f"Test {memory_type}"
        )
        assert memory.memory_type == memory_type


def test_invalid_memory_type():
    """Test that invalid memory type raises ValueError."""
    with pytest.raises(ValueError, match="memory_type must be one of"):
        EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type="invalid_type",
            summary="Test"
        )


def test_emotional_valence_range():
    """Test emotional valence validation."""
    # Valid values
    EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        emotional_valence=-1.0
    )
    
    EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        emotional_valence=0.0
    )
    
    EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        emotional_valence=1.0
    )
    
    # Invalid values
    with pytest.raises(ValueError):
        EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type="conversation",
            summary="Test",
            emotional_valence=-1.1
        )
    
    with pytest.raises(ValueError):
        EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type="conversation",
            summary="Test",
            emotional_valence=1.1
        )


def test_embedding_dimensions_valid():
    """Test that valid 512-dim embeddings are accepted."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        embedding=[0.1] * 512
    )
    
    assert len(memory.embedding) == 512


def test_embedding_dimensions_invalid():
    """Test that invalid embedding dimensions raise ValueError."""
    # Too short
    with pytest.raises(ValueError, match="Embedding must have 512 dimensions"):
        EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type="conversation",
            summary="Test",
            embedding=[0.1] * 256
        )
    
    # Too long
    with pytest.raises(ValueError, match="Embedding must have 512 dimensions"):
        EpisodicMemory(
            agent_id="agent_123",
            day_number=1,
            memory_type="conversation",
            summary="Test",
            embedding=[0.1] * 1024
        )


def test_embedding_none_allowed():
    """Test that embedding can be None."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    assert memory.embedding is None


def test_memory_id_auto_generation():
    """Test that memory_id is automatically generated."""
    memory1 = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    memory2 = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    # Each memory should have a unique ID
    assert memory1.memory_id != memory2.memory_id


def test_memory_id_custom():
    """Test that custom memory_id can be provided."""
    custom_id = "my_custom_memory_id"
    memory = EpisodicMemory(
        memory_id=custom_id,
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    assert memory.memory_id == custom_id


def test_participants_list():
    """Test participants field handling."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        participants=["agent_123", "agent_456", "agent_789"]
    )
    
    assert len(memory.participants) == 3
    assert "agent_123" in memory.participants
    assert "agent_456" in memory.participants
    assert "agent_789" in memory.participants


def test_suspicion_delta_optional():
    """Test that suspicion_delta is optional."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    assert memory.suspicion_delta is None


def test_created_at_auto_generation():
    """Test that created_at is automatically generated."""
    before = datetime.utcnow()
    
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test"
    )
    
    after = datetime.utcnow()
    
    assert before <= memory.created_at <= after


def test_model_serialization():
    """Test that EpisodicMemory can be serialized to dict."""
    memory = EpisodicMemory(
        agent_id="agent_123",
        day_number=1,
        memory_type="conversation",
        summary="Test",
        participants=["agent_456"],
        emotional_valence=0.5
    )
    
    memory_dict = memory.model_dump()
    
    assert memory_dict["agent_id"] == "agent_123"
    assert memory_dict["day_number"] == 1
    assert memory_dict["memory_type"] == "conversation"
    assert memory_dict["summary"] == "Test"
    assert memory_dict["participants"] == ["agent_456"]
    assert memory_dict["emotional_valence"] == 0.5


def test_model_deserialization():
    """Test that EpisodicMemory can be deserialized from dict."""
    memory_dict = {
        "memory_id": "test_id",
        "agent_id": "agent_123",
        "day_number": 1,
        "memory_type": "conversation",
        "summary": "Test",
        "participants": ["agent_456"],
        "emotional_valence": 0.5,
        "suspicion_delta": {"agent_456": 0.1},
        "embedding": [0.1] * 512,
        "created_at": datetime.utcnow().isoformat()
    }
    
    memory = EpisodicMemory(**memory_dict)
    
    assert memory.memory_id == "test_id"
    assert memory.agent_id == "agent_123"
    assert memory.day_number == 1
    assert memory.memory_type == "conversation"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
