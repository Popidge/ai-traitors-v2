"""Tests for participant filtering in memory manager."""

import pytest
from src.agents.memory_manager import MemoryManager


@pytest.fixture
def memory_manager():
    """Create a MemoryManager for testing."""
    return MemoryManager()


def test_filter_tower_conversation(memory_manager):
    """Test filtering memories for Tower conversation (traitors only)."""
    stm = [
        {"speaker": "traitor1", "content": "Let's discuss strategy", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "traitor2", "content": "I agree", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "faithful1", "content": "Hello everyone", "timestamp": "2024-01-01T10:02:00"},
        {"speaker": "traitor1", "content": "We should murder someone", "timestamp": "2024-01-01T10:03:00"},
    ]
    participants = ["traitor1", "traitor2"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="tower",
        participants=participants
    )

    # Should only include traitor messages
    assert len(filtered) == 3
    assert all(msg["speaker"] in participants for msg in filtered)
    assert not any(msg["speaker"] == "faithful1" for msg in filtered)


def test_filter_breakfast_conversation(memory_manager):
    """Test filtering memories for Breakfast conversation (all memories)."""
    stm = [
        {"speaker": "agent1", "content": "Hello", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "agent2", "content": "Hi there", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "victim", "content": "Goodbye", "timestamp": "2024-01-01T10:02:00"},
    ]
    participants = ["agent1", "agent2", "agent3"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="breakfast",
        participants=participants
    )

    # Should include all memories
    assert len(filtered) == 3
    assert filtered == stm  # Should be identical


def test_filter_private_conversation(memory_manager):
    """Test filtering memories for Private conversation (participants only)."""
    stm = [
        {"speaker": "agent1", "content": "Hello agent2", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "agent2", "content": "Hi agent1", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "agent3", "content": "Can I join?", "timestamp": "2024-01-01T10:02:00"},
    ]
    participants = ["agent1", "agent2"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="private",
        participants=participants
    )

    # Should only include messages from participants
    assert len(filtered) == 2
    assert all(msg["speaker"] in participants for msg in filtered)
    assert not any(msg["speaker"] == "agent3" for msg in filtered)


def test_filter_round_table_conversation(memory_manager):
    """Test filtering memories for Round Table conversation (all memories)."""
    stm = [
        {"speaker": "agent1", "content": "Hello everyone", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "agent2", "content": "Hi", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "agent3", "content": "Good morning", "timestamp": "2024-01-01T10:02:00"},
    ]
    participants = ["agent1", "agent2", "agent3"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="round_table",
        participants=participants
    )

    # Should include all memories
    assert len(filtered) == 3
    assert filtered == stm  # Should be identical


def test_filter_unknown_conversation_type(memory_manager):
    """Test filtering with unknown conversation type (default to all memories)."""
    stm = [
        {"speaker": "agent1", "content": "Hello", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "agent2", "content": "Hi", "timestamp": "2024-01-01T10:01:00"},
    ]
    participants = ["agent1"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="unknown_type",
        participants=participants
    )

    # Default behavior: show all memories
    assert len(filtered) == 2
    assert filtered == stm


def test_filter_empty_stm(memory_manager):
    """Test filtering with empty STM."""
    stm = []
    participants = ["agent1", "agent2"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="tower",
        participants=participants
    )

    assert len(filtered) == 0


def test_filter_tower_with_single_participant(memory_manager):
    """Test Tower filtering with single participant."""
    stm = [
        {"speaker": "traitor1", "content": "I'm alone", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "traitor2", "content": "Can't hear me", "timestamp": "2024-01-01T10:01:00"},
    ]
    participants = ["traitor1"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="tower",
        participants=participants
    )

    # Should only include traitor1's messages
    assert len(filtered) == 1
    assert filtered[0]["speaker"] == "traitor1"


def test_filter_preserves_order(memory_manager):
    """Test that filtering preserves message order."""
    stm = [
        {"speaker": "traitor1", "content": "First", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "faithful1", "content": "Second", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "traitor2", "content": "Third", "timestamp": "2024-01-01T10:02:00"},
        {"speaker": "traitor1", "content": "Fourth", "timestamp": "2024-01-01T10:03:00"},
    ]
    participants = ["traitor1", "traitor2"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="tower",
        participants=participants
    )

    # Should preserve order of traitor messages
    assert len(filtered) == 3
    assert filtered[0]["content"] == "First"
    assert filtered[1]["content"] == "Third"
    assert filtered[2]["content"] == "Fourth"


def test_filter_private_with_multiple_participants(memory_manager):
    """Test Private filtering with multiple participants."""
    stm = [
        {"speaker": "agent1", "content": "Hello agent2", "timestamp": "2024-01-01T10:00:00"},
        {"speaker": "agent2", "content": "Hi agent1", "timestamp": "2024-01-01T10:01:00"},
        {"speaker": "agent3", "content": "I'm not invited", "timestamp": "2024-01-01T10:02:00"},
        {"speaker": "agent4", "content": "Me neither", "timestamp": "2024-01-01T10:03:00"},
        {"speaker": "agent1", "content": "Bye agent2", "timestamp": "2024-01-01T10:04:00"},
    ]
    participants = ["agent1", "agent2"]

    filtered = memory_manager.filter_memories_by_context(
        stm=stm,
        conversation_type="private",
        participants=participants
    )

    # Should only include messages from agent1 and agent2
    assert len(filtered) == 3
    assert all(msg["speaker"] in participants for msg in filtered)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
