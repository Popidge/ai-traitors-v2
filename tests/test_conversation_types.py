"""Tests for ConversationType enum."""

import pytest
from src.models.conversation import ConversationType


def test_conversation_type_tower_exists():
    """Test that TOWER enum value exists."""
    assert hasattr(ConversationType, 'TOWER')
    assert ConversationType.TOWER.value == "tower"


def test_conversation_type_breakfast_exists():
    """Test that BREAKFAST enum value exists."""
    assert hasattr(ConversationType, 'BREAKFAST')
    assert ConversationType.BREAKFAST.value == "breakfast"


def test_conversation_type_user_agent_exists():
    """Test that USER_AGENT enum value exists."""
    assert hasattr(ConversationType, 'USER_AGENT')
    assert ConversationType.USER_AGENT.value == "user_agent"


def test_conversation_type_agent_agent_exists():
    """Test that AGENT_AGENT enum value exists."""
    assert hasattr(ConversationType, 'AGENT_AGENT')
    assert ConversationType.AGENT_AGENT.value == "agent_agent"


def test_conversation_type_round_table_exists():
    """Test that ROUND_TABLE enum value exists."""
    assert hasattr(ConversationType, 'ROUND_TABLE')
    assert ConversationType.ROUND_TABLE.value == "round_table"


def test_conversation_type_values_are_unique():
    """Test that all enum values are unique."""
    values = [ct.value for ct in ConversationType]
    assert len(values) == len(set(values)), "ConversationType values must be unique"


def test_conversation_type_count():
    """Test that we have the expected number of conversation types."""
    # Should have 5 types: USER_AGENT, AGENT_AGENT, ROUND_TABLE, TOWER, BREAKFAST
    assert len(list(ConversationType)) == 5


def test_conversation_type_iteration():
    """Test that we can iterate over all conversation types."""
    types = list(ConversationType)
    assert len(types) == 5
    assert ConversationType.USER_AGENT in types
    assert ConversationType.AGENT_AGENT in types
    assert ConversationType.ROUND_TABLE in types
    assert ConversationType.TOWER in types
    assert ConversationType.BREAKFAST in types


def test_conversation_type_comparison():
    """Test that conversation types can be compared."""
    assert ConversationType.TOWER == "tower"
    assert ConversationType.BREAKFAST == "breakfast"
    assert ConversationType.TOWER != ConversationType.BREAKFAST


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
