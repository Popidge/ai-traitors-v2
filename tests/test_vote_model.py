"""Tests for Vote model."""

import pytest
from datetime import datetime
from src.models.vote import Vote


def test_vote_creation():
    """Test creating a vote with all fields."""
    vote = Vote(
        day_number=1,
        voter_id="agent1",
        target_id="agent2",
        reasoning="They seem suspicious"
    )
    
    assert vote.day_number == 1
    assert vote.voter_id == "agent1"
    assert vote.target_id == "agent2"
    assert vote.reasoning == "They seem suspicious"
    assert isinstance(vote.vote_id, str)
    assert isinstance(vote.timestamp, datetime)


def test_vote_with_default_reasoning():
    """Test creating a vote with empty reasoning."""
    vote = Vote(
        day_number=2,
        voter_id="agent1",
        target_id="agent2"
    )
    
    assert vote.reasoning == ""


def test_vote_model_dump_serializes_datetime():
    """Test that model_dump serializes datetime to ISO string."""
    vote = Vote(
        day_number=1,
        voter_id="agent1",
        target_id="agent2",
        reasoning="Test reasoning"
    )
    
    dumped = vote.model_dump()
    
    assert "timestamp" in dumped
    assert isinstance(dumped["timestamp"], str)
    # Verify it's a valid ISO format
    datetime.fromisoformat(dumped["timestamp"])


def test_vote_with_custom_id():
    """Test creating a vote with custom vote_id."""
    vote = Vote(
        vote_id="custom_vote_123",
        day_number=1,
        voter_id="agent1",
        target_id="agent2"
    )
    
    assert vote.vote_id == "custom_vote_123"


def test_vote_all_required_fields():
    """Test that all required fields are present."""
    with pytest.raises(Exception):  # Pydantic validation error
        Vote(
            day_number=1,
            # Missing voter_id and target_id
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
