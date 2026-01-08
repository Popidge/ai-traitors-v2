"""Test SQLite schema creation and basic operations."""

import pytest
import tempfile
from pathlib import Path
from src.storage.sqlite_store import SQLiteStore


def test_sqlite_schema_creation():
    """Test that SQLite schema is created correctly."""
    # Use temporary database for testing
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        
        # Create store
        store = SQLiteStore(str(db_path))
        
        # Verify tables exist
        cursor = store.conn.cursor()
        
        # Check episodic_memories table
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='episodic_memories'
        """)
        result = cursor.fetchone()
        assert result is not None, "episodic_memories table should exist"
        
        # Check votes table
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='votes'
        """)
        result = cursor.fetchone()
        assert result is not None, "votes table should exist"
        
        # Check indexes
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='index' AND name LIKE 'idx_%'
        """)
        indexes = cursor.fetchall()
        assert len(indexes) >= 3, "Should have at least 3 indexes"
        
        store.close()
        
        print("✅ SQLite schema creation test passed!")


def test_store_episodic_memory():
    """Test storing and retrieving episodic memories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = SQLiteStore(str(db_path))
        
        # Store a memory
        memory_id = "test_memory_1"
        agent_id = "agent_123"
        day_number = 1
        memory_type = "conversation"
        summary = "Test conversation summary"
        participants = ["agent_123", "agent_456"]
        emotional_valence = 0.5
        suspicion_delta = 0.1
        embedding = [0.1] * 512  # Dummy embedding
        
        store.store_episodic_memory(
            memory_id=memory_id,
            agent_id=agent_id,
            day_number=day_number,
            memory_type=memory_type,
            summary=summary,
            participants=participants,
            emotional_valence=emotional_valence,
            suspicion_delta=suspicion_delta,
            embedding=embedding
        )
        
        # Retrieve the memory
        memories = store.get_memories_by_day(agent_id, day_number)
        
        assert len(memories) == 1, "Should have 1 memory"
        assert memories[0]["memory_id"] == memory_id
        assert memories[0]["agent_id"] == agent_id
        assert memories[0]["day_number"] == day_number
        assert memories[0]["memory_type"] == memory_type
        assert memories[0]["summary"] == summary
        assert memories[0]["participants"] == participants
        assert memories[0]["emotional_valence"] == emotional_valence
        assert memories[0]["suspicion_delta"] == suspicion_delta
        
        store.close()
        
        print("✅ Store episodic memory test passed!")


def test_store_vote():
    """Test storing and retrieving votes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = SQLiteStore(str(db_path))
        
        # Store a vote
        vote_id = "test_vote_1"
        day_number = 1
        voter_id = "agent_123"
        target_id = "agent_456"
        reasoning = "I suspect them because..."
        
        store.store_vote(
            vote_id=vote_id,
            day_number=day_number,
            voter_id=voter_id,
            target_id=target_id,
            reasoning=reasoning
        )
        
        # Retrieve the vote
        votes = store.get_votes_by_day(day_number)
        
        assert len(votes) == 1, "Should have 1 vote"
        assert votes[0]["vote_id"] == vote_id
        assert votes[0]["day_number"] == day_number
        assert votes[0]["voter_id"] == voter_id
        assert votes[0]["target_id"] == target_id
        assert votes[0]["reasoning"] == reasoning
        
        store.close()
        
        print("✅ Store vote test passed!")


def test_retrieve_memories_by_type():
    """Test filtering memories by type."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = SQLiteStore(str(db_path))
        
        # Store memories of different types
        store.store_episodic_memory(
            memory_id="conv_1",
            agent_id="agent_123",
            day_number=1,
            memory_type="conversation",
            summary="Conversation",
            participants=["agent_123", "agent_456"],
            embedding=[0.1] * 512
        )
        
        store.store_episodic_memory(
            memory_id="obs_1",
            agent_id="agent_123",
            day_number=1,
            memory_type="observation",
            summary="Observation",
            participants=["agent_123"],
            embedding=[0.2] * 512
        )
        
        # Retrieve only conversation memories
        conv_memories = store.get_memories_by_type("agent_123", "conversation")
        
        assert len(conv_memories) == 1, "Should have 1 conversation memory"
        assert conv_memories[0]["memory_type"] == "conversation"
        
        store.close()
        
        print("✅ Retrieve memories by type test passed!")


def test_delete_agent_memories():
    """Test deleting all memories for an agent."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = SQLiteStore(str(db_path))
        
        # Store multiple memories for an agent
        for i in range(3):
            store.store_episodic_memory(
                memory_id=f"mem_{i}",
                agent_id="agent_123",
                day_number=i + 1,
                memory_type="conversation",
                summary=f"Memory {i}",
                participants=["agent_123"],
                embedding=[0.1] * 512
            )
        
        # Verify memories exist
        memories = store.get_memories_by_day("agent_123", 1)
        assert len(memories) == 1, "Should have 1 memory from day 1"
        
        # Delete all memories
        store.delete_agent_memories("agent_123")
        
        # Verify deletion
        memories = store.get_memories_by_day("agent_123", 1)
        assert len(memories) == 0, "Should have 0 memories after deletion"
        
        store.close()
        
        print("✅ Delete agent memories test passed!")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
