"""Test SemanticMemory model validation and functionality."""

import pytest
from src.models.memory import SemanticMemory


def test_semantic_memory_creation():
    """Test creating a valid SemanticMemory."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "trustworthiness": {"agent_456": 0.7, "agent_789": 0.3},
            "role_suspicions": {
                "agent_456": {
                    "is_suspicious": False,
                    "confidence": 0.2,
                    "evidence": []
                }
            }
        },
        personality_drift={
            "openness": [
                {"day": 1, "value": 0.5, "trigger": "Initial state"},
                {"day": 3, "value": 0.6, "trigger": "Successful deception"}
            ]
        },
        strategic_insights=["Traitors tend to speak less in groups"],
        last_updated=5
    )
    
    assert memory.agent_id == "agent_123"
    assert memory.core_beliefs["trustworthiness"]["agent_456"] == 0.7
    assert len(memory.personality_drift["openness"]) == 2
    assert len(memory.strategic_insights) == 1
    assert memory.last_updated == 5


def test_semantic_memory_defaults():
    """Test SemanticMemory with default values."""
    memory = SemanticMemory(
        agent_id="agent_123"
    )
    
    assert memory.agent_id == "agent_123"
    assert memory.core_beliefs == {}
    assert memory.personality_drift == {}
    assert memory.strategic_insights == []
    assert memory.last_updated == 0


def test_trustworthiness_validation_valid():
    """Test that valid trustworthiness values are accepted."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "trustworthiness": {
                "agent_456": 0.0,
                "agent_789": 0.5,
                "agent_999": 1.0
            }
        }
    )
    
    assert memory.core_beliefs["trustworthiness"]["agent_456"] == 0.0
    assert memory.core_beliefs["trustworthiness"]["agent_789"] == 0.5
    assert memory.core_beliefs["trustworthiness"]["agent_999"] == 1.0


def test_trustworthiness_validation_invalid_low():
    """Test that trustworthiness below 0.0 raises ValueError."""
    with pytest.raises(ValueError, match="Trustworthiness for agent_456 must be between 0.0 and 1.0"):
        SemanticMemory(
            agent_id="agent_123",
            core_beliefs={
                "trustworthiness": {"agent_456": -0.1}
            }
        )


def test_trustworthiness_validation_invalid_high():
    """Test that trustworthiness above 1.0 raises ValueError."""
    with pytest.raises(ValueError, match="Trustworthiness for agent_456 must be between 0.0 and 1.0"):
        SemanticMemory(
            agent_id="agent_123",
            core_beliefs={
                "trustworthiness": {"agent_456": 1.1}
            }
        )


def test_trustworthiness_validation_invalid_type():
    """Test that non-numeric trustworthiness raises ValueError."""
    with pytest.raises(ValueError, match="Trustworthiness for agent_456 must be a number"):
        SemanticMemory(
            agent_id="agent_123",
            core_beliefs={
                "trustworthiness": {"agent_456": "high"}
            }
        )


def test_personality_drift_validation_valid():
    """Test that valid personality drift is accepted."""
    memory = SemanticMemory(
        agent_id="agent_123",
        personality_drift={
            "openness": [
                {"day": 1, "value": 0.5, "trigger": "Initial"},
                {"day": 2, "value": 0.6, "trigger": "Change"}
            ],
            "neuroticism": [
                {"day": 1, "value": 0.4, "trigger": "Initial"}
            ]
        }
    )
    
    assert len(memory.personality_drift["openness"]) == 2
    assert len(memory.personality_drift["neuroticism"]) == 1


def test_personality_drift_validation_not_list():
    """Test that non-list personality drift raises ValidationError."""
    with pytest.raises(Exception):  # Pydantic raises ValidationError for type mismatch
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": {"day": 1, "value": 0.5, "trigger": "Initial"}
            }
        )


def test_personality_drift_validation_not_dict():
    """Test that non-dict drift entry raises ValidationError."""
    with pytest.raises(Exception):  # Pydantic raises ValidationError for type mismatch
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": ["not a dict"]
            }
        )


def test_personality_drift_validation_missing_fields():
    """Test that drift entry with missing required fields raises ValueError."""
    with pytest.raises(ValueError, match="Drift entry 0 for axis 'openness' missing required fields"):
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": [
                    {"day": 1, "value": 0.5}  # Missing 'trigger'
                ]
            }
        )


def test_personality_drift_validation_invalid_value_type():
    """Test that non-numeric drift value raises ValueError."""
    with pytest.raises(ValueError, match="Drift value for axis 'openness' entry 0 must be a number"):
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": [
                    {"day": 1, "value": "high", "trigger": "Initial"}
                ]
            }
        )


def test_personality_drift_validation_invalid_day_type():
    """Test that non-integer drift day raises ValueError."""
    with pytest.raises(ValueError, match="Drift day for axis 'openness' entry 0 must be an integer"):
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": [
                    {"day": "1", "value": 0.5, "trigger": "Initial"}
                ]
            }
        )


def test_personality_drift_validation_invalid_trigger_type():
    """Test that non-string drift trigger raises ValueError."""
    with pytest.raises(ValueError, match="Drift trigger for axis 'openness' entry 0 must be a string"):
        SemanticMemory(
            agent_id="agent_123",
            personality_drift={
                "openness": [
                    {"day": 1, "value": 0.5, "trigger": 123}
                ]
            }
        )


def test_last_updated_validation_valid():
    """Test that valid last_updated values are accepted."""
    memory1 = SemanticMemory(agent_id="agent_123", last_updated=0)
    memory2 = SemanticMemory(agent_id="agent_123", last_updated=5)
    memory3 = SemanticMemory(agent_id="agent_123", last_updated=100)
    
    assert memory1.last_updated == 0
    assert memory2.last_updated == 5
    assert memory3.last_updated == 100


def test_last_updated_validation_invalid():
    """Test that negative last_updated raises ValueError."""
    with pytest.raises(ValueError, match="last_updated must be non-negative"):
        SemanticMemory(
            agent_id="agent_123",
            last_updated=-1
        )


def test_get_trustworthiness():
    """Test getting trustworthiness for a specific agent."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "trustworthiness": {
                "agent_456": 0.7,
                "agent_789": 0.3
            }
        }
    )
    
    assert memory.get_trustworthiness("agent_456") == 0.7
    assert memory.get_trustworthiness("agent_789") == 0.3
    assert memory.get_trustworthiness("agent_999") is None


def test_set_trustworthiness():
    """Test setting trustworthiness for a specific agent."""
    memory = SemanticMemory(agent_id="agent_123")
    
    # Set trustworthiness
    memory.set_trustworthiness("agent_456", 0.7)
    
    assert memory.get_trustworthiness("agent_456") == 0.7
    assert "trustworthiness" in memory.core_beliefs


def test_set_trustworthiness_invalid():
    """Test that setting invalid trustworthiness raises ValueError."""
    memory = SemanticMemory(agent_id="agent_123")
    
    with pytest.raises(ValueError, match="Trust level must be between 0.0 and 1.0"):
        memory.set_trustworthiness("agent_456", 1.5)


def test_set_trustworthiness_update():
    """Test that setting trustworthiness updates existing value."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "trustworthiness": {"agent_456": 0.5}
        }
    )
    
    memory.set_trustworthiness("agent_456", 0.8)
    
    assert memory.get_trustworthiness("agent_456") == 0.8


def test_get_role_suspicion():
    """Test getting role suspicion for a specific agent."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "role_suspicions": {
                "agent_456": {
                    "is_suspicious": False,
                    "confidence": 0.2,
                    "evidence": []
                }
            }
        }
    )
    
    suspicion = memory.get_role_suspicion("agent_456")
    assert suspicion is not None
    assert suspicion["is_suspicious"] is False
    assert suspicion["confidence"] == 0.2
    
    assert memory.get_role_suspicion("agent_789") is None


def test_set_role_suspicion():
    """Test setting role suspicion for a specific agent."""
    memory = SemanticMemory(agent_id="agent_123")
    
    suspicion = {
        "is_suspicious": True,
        "confidence": 0.8,
        "evidence": ["Acted nervous"]
    }
    
    memory.set_role_suspicion("agent_456", suspicion)
    
    result = memory.get_role_suspicion("agent_456")
    assert result is not None
    assert result["is_suspicious"] is True
    assert result["confidence"] == 0.8


def test_add_drift_entry():
    """Test adding a personality drift entry."""
    memory = SemanticMemory(agent_id="agent_123")
    
    memory.add_drift_entry("openness", 0.6, "Successful deception", 3)
    
    assert "openness" in memory.personality_drift
    assert len(memory.personality_drift["openness"]) == 1
    assert memory.personality_drift["openness"][0]["day"] == 3
    assert memory.personality_drift["openness"][0]["value"] == 0.6
    assert memory.personality_drift["openness"][0]["trigger"] == "Successful deception"


def test_add_multiple_drift_entries():
    """Test adding multiple drift entries to same axis."""
    memory = SemanticMemory(agent_id="agent_123")
    
    memory.add_drift_entry("openness", 0.5, "Initial", 1)
    memory.add_drift_entry("openness", 0.6, "Change 1", 2)
    memory.add_drift_entry("openness", 0.7, "Change 2", 3)
    
    assert len(memory.personality_drift["openness"]) == 3
    assert memory.personality_drift["openness"][-1]["value"] == 0.7


def test_get_latest_drift_value():
    """Test getting latest drift value for an axis."""
    memory = SemanticMemory(
        agent_id="agent_123",
        personality_drift={
            "openness": [
                {"day": 1, "value": 0.5, "trigger": "Initial"},
                {"day": 2, "value": 0.6, "trigger": "Change"},
                {"day": 3, "value": 0.7, "trigger": "Final"}
            ]
        }
    )
    
    assert memory.get_latest_drift_value("openness") == 0.7


def test_get_latest_drift_value_empty():
    """Test getting latest drift value when no entries exist."""
    memory = SemanticMemory(agent_id="agent_123")
    
    assert memory.get_latest_drift_value("openness") is None


def test_get_latest_drift_value_nonexistent_axis():
    """Test getting latest drift value for non-existent axis."""
    memory = SemanticMemory(
        agent_id="agent_123",
        personality_drift={
            "openness": [{"day": 1, "value": 0.5, "trigger": "Initial"}]
        }
    )
    
    assert memory.get_latest_drift_value("neuroticism") is None


def test_add_strategic_insight():
    """Test adding a strategic insight."""
    memory = SemanticMemory(agent_id="agent_123")
    
    memory.add_strategic_insight("Traitors tend to speak less in groups")
    
    assert len(memory.strategic_insights) == 1
    assert "Traitors tend to speak less in groups" in memory.strategic_insights


def test_add_multiple_insights():
    """Test adding multiple strategic insights."""
    memory = SemanticMemory(agent_id="agent_123")
    
    memory.add_strategic_insight("Insight 1")
    memory.add_strategic_insight("Insight 2")
    memory.add_strategic_insight("Insight 3")
    
    assert len(memory.strategic_insights) == 3


def test_add_duplicate_insight():
    """Test that duplicate insights are not added."""
    memory = SemanticMemory(agent_id="agent_123")
    
    memory.add_strategic_insight("Traitors speak less")
    memory.add_strategic_insight("Traitors speak less")
    
    assert len(memory.strategic_insights) == 1


def test_get_insights_count():
    """Test getting insights count."""
    memory = SemanticMemory(
        agent_id="agent_123",
        strategic_insights=["Insight 1", "Insight 2", "Insight 3"]
    )
    
    assert memory.get_insights_count() == 3


def test_get_insights_count_empty():
    """Test getting insights count when empty."""
    memory = SemanticMemory(agent_id="agent_123")
    
    assert memory.get_insights_count() == 0


def test_update_day():
    """Test updating last_updated day."""
    memory = SemanticMemory(agent_id="agent_123", last_updated=0)
    
    memory.update_day(5)
    
    assert memory.last_updated == 5


def test_update_day_invalid():
    """Test that updating with negative day raises ValueError."""
    memory = SemanticMemory(agent_id="agent_123")
    
    with pytest.raises(ValueError, match="Day must be non-negative"):
        memory.update_day(-1)


def test_model_serialization():
    """Test that SemanticMemory can be serialized to dict."""
    memory = SemanticMemory(
        agent_id="agent_123",
        core_beliefs={
            "trustworthiness": {"agent_456": 0.7}
        },
        personality_drift={
            "openness": [{"day": 1, "value": 0.5, "trigger": "Initial"}]
        },
        strategic_insights=["Insight 1"],
        last_updated=3
    )
    
    memory_dict = memory.model_dump()
    
    assert memory_dict["agent_id"] == "agent_123"
    assert memory_dict["core_beliefs"]["trustworthiness"]["agent_456"] == 0.7
    assert memory_dict["last_updated"] == 3


def test_model_deserialization():
    """Test that SemanticMemory can be deserialized from dict."""
    memory_dict = {
        "agent_id": "agent_123",
        "core_beliefs": {
            "trustworthiness": {"agent_456": 0.7},
            "role_suspicions": {}
        },
        "personality_drift": {
            "openness": [{"day": 1, "value": 0.5, "trigger": "Initial"}]
        },
        "strategic_insights": ["Insight 1"],
        "last_updated": 3
    }
    
    memory = SemanticMemory(**memory_dict)
    
    assert memory.agent_id == "agent_123"
    assert memory.core_beliefs["trustworthiness"]["agent_456"] == 0.7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
