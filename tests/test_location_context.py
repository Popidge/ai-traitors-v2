"""Tests for location context in prompts."""

import pytest
from src.models.agent import Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.llm.prompts import build_agent_prompt, build_tower_prompt, build_breakfast_prompt


@pytest.fixture
def sample_persona():
    """Create a sample persona for testing."""
    return Persona(
        agent_id="test_agent",
        name="Test Agent",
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
    )


def test_prompt_without_location(sample_persona):
    """Test that prompt works without location parameter."""
    game_state = {
        "day": 1,
        "phase": "setup",
        "alive_players": ["agent1", "agent2"]
    }
    memories = "No recent memories."

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state
    )

    assert "Test Agent" in prompt
    assert "Day: 1" in prompt
    assert "Phase: setup" in prompt
    # Role is now in IDENTITY section
    assert "- Your role: faithful" in prompt
    # Location section should not be present
    assert "LOCATION:" not in prompt


def test_prompt_with_tower_location(sample_persona):
    """Test that prompt includes Tower location context."""
    game_state = {
        "day": 2,
        "phase": "tower",
        "alive_players": ["agent1", "agent2", "agent3"]
    }
    memories = "Recent conversations:\n- agent1: Hello"
    participants = ["traitor1", "traitor2"]

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        location="Tower",
        participants=participants
    )

    assert "LOCATION: Tower" in prompt
    assert "You are in the Tower with your fellow traitors" in prompt
    assert "Only traitors are present" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: traitor1, traitor2" in prompt


def test_prompt_with_breakfast_location(sample_persona):
    """Test that prompt includes Breakfast location context."""
    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": ["agent1", "agent2", "agent3"],
        "murdered_this_night": "victim_agent"
    }
    memories = "Recent conversations:\n- agent1: Hello"
    participants = ["agent1", "agent2", "agent3"]

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        location="Breakfast",
        participants=participants
    )

    assert "LOCATION: Breakfast" in prompt
    assert "You are at breakfast" in prompt
    assert "was found murdered last night" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: agent1, agent2, agent3" in prompt


def test_prompt_with_private_location(sample_persona):
    """Test that prompt includes Private Conversation location context."""
    game_state = {
        "day": 1,
        "phase": "breakout",
        "alive_players": ["agent1", "agent2"]
    }
    memories = "Recent conversations:\n- agent1: Hello"
    participants = ["agent1", "agent2"]

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        location="Private Conversation",
        participants=participants
    )

    assert "LOCATION: Private Conversation" in prompt
    assert "You are in a private conversation" in prompt
    # Check that prompt mentions participants can hear this conversation
    assert "can hear this conversation" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: agent1, agent2" in prompt


def test_prompt_with_round_table_location(sample_persona):
    """Test that prompt includes Round Table location context."""
    game_state = {
        "day": 1,
        "phase": "round_table",
        "alive_players": ["agent1", "agent2", "agent3"]
    }
    memories = "Recent conversations:\n- agent1: Hello"
    participants = ["agent1", "agent2", "agent3"]

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        location="Round Table",
        participants=participants
    )

    assert "LOCATION: Round Table" in prompt
    assert "You are at the Round Table with all the other agents" in prompt
    assert "Everyone can hear what you say" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: agent1, agent2, agent3" in prompt


def test_tower_prompt_function(sample_persona):
    """Test build_tower_prompt function."""
    game_state = {
        "day": 2,
        "phase": "tower",
        "alive_players": ["agent1", "agent2"]
    }
    memories = "Recent conversations:\n- traitor1: Let's discuss strategy"
    participants = ["traitor1", "traitor2"]

    prompt = build_tower_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        participants=participants
    )

    assert "LOCATION: Tower" in prompt
    assert "You are in the Tower with your fellow traitors" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: traitor1, traitor2" in prompt


def test_breakfast_prompt_function(sample_persona):
    """Test build_breakfast_prompt function."""
    game_state = {
        "day": 2,
        "phase": "breakfast",
        "alive_players": ["agent1", "agent2"],
        "murdered_this_night": "victim_agent"
    }
    memories = "Recent conversations:\n- agent1: Hello"
    participants = ["agent1", "agent2"]

    prompt = build_breakfast_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        participants=participants
    )

    assert "LOCATION: Breakfast" in prompt
    assert "You are at breakfast" in prompt
    assert "was found murdered last night" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION: agent1, agent2" in prompt


def test_prompt_includes_participants_list(sample_persona):
    """Test that prompt includes participant list when provided."""
    game_state = {"day": 1, "phase": "setup", "alive_players": []}
    memories = "No recent memories."
    participants = ["agent1", "agent2", "agent3"]

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        participants=participants
    )

    assert "PARTICIPANTS IN THIS CONVERSATION: agent1, agent2, agent3" in prompt


def test_prompt_without_participants(sample_persona):
    """Test that prompt works without participants parameter."""
    game_state = {"day": 1, "phase": "setup", "alive_players": []}
    memories = "No recent memories."

    prompt = build_agent_prompt(
        persona=sample_persona,
        memories=memories,
        game_state=game_state,
        location="Tower"
    )

    # Should have location but no participants section
    assert "LOCATION: Tower" in prompt
    assert "PARTICIPANTS IN THIS CONVERSATION:" not in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
