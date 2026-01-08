"""Test SemanticMemoryManager functionality."""

import pytest
import tempfile
from pathlib import Path
from src.models.memory import SemanticMemory
from src.agents.semantic_memory_manager import SemanticMemoryManager
from src.storage.json_store import JSONStore


@pytest.fixture
def temp_data_dir():
    """Create a temporary data directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def json_store(temp_data_dir):
    """Create a JSONStore with temporary directory."""
    store = JSONStore(str(temp_data_dir))
    yield store


@pytest.fixture
def semantic_manager(json_store):
    """Create a SemanticMemoryManager with test store."""
    manager = SemanticMemoryManager(store=json_store)
    yield manager


def test_load_semantic_memory_not_found(semantic_manager):
    """Test loading semantic memory that doesn't exist."""
    result = semantic_manager.load_semantic_memory("agent_123")
    
    assert result is None


def test_save_and_load_semantic_memory(semantic_manager):
    """Test saving and loading semantic memory."""
    semantic = SemanticMemory(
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
    
    # Save
    semantic_manager.save_semantic_memory(semantic)
    
    # Load
    loaded = semantic_manager.load_semantic_memory("agent_123")
    
    assert loaded is not None
    assert loaded.agent_id == "agent_123"
    assert loaded.core_beliefs["trustworthiness"]["agent_456"] == 0.7
    assert loaded.last_updated == 3


def test_initialize_semantic_memory(semantic_manager):
    """Test initializing semantic memory for a new agent."""
    other_agents = ["agent_456", "agent_789"]
    
    semantic = semantic_manager.initialize_semantic_memory("agent_123", other_agents)
    
    assert semantic.agent_id == "agent_123"
    assert "trustworthiness" in semantic.core_beliefs
    assert "role_suspicions" in semantic.core_beliefs
    
    # Check trustworthiness initialized to 0.5 for all agents
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.5
    assert semantic.core_beliefs["trustworthiness"]["agent_789"] == 0.5
    
    # Check role suspicions initialized
    assert "agent_456" in semantic.core_beliefs["role_suspicions"]
    assert "agent_789" in semantic.core_beliefs["role_suspicions"]
    
    # Check default values
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["is_suspicious"] is False
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["confidence"] == 0.0
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["evidence"] == []
    
    assert semantic.personality_drift == {}
    assert semantic.strategic_insights == []
    assert semantic.last_updated == 0


def test_initialize_semantic_memory_persists(semantic_manager):
    """Test that initialized semantic memory persists to storage."""
    other_agents = ["agent_456"]
    
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", other_agents)
    
    # Load from storage
    loaded = semantic_manager.load_semantic_memory("agent_123")
    
    assert loaded is not None
    assert loaded.agent_id == "agent_123"


def test_update_beliefs_new_agent(semantic_manager):
    """Test updating beliefs for an agent that doesn't exist yet."""
    new_beliefs = {
        "trustworthiness": {"agent_456": 0.7},
        "role_suspicions": {
            "agent_456": {
                "is_suspicious": True,
                "confidence": 0.8,
                "evidence": ["Acted nervous"]
            }
        }
    }
    
    semantic = semantic_manager.update_beliefs("agent_123", new_beliefs)
    
    assert semantic.agent_id == "agent_123"
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.7
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["is_suspicious"] is True


def test_update_beliefs_existing_agent(semantic_manager):
    """Test updating beliefs for an agent that already exists."""
    # First, create semantic memory
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Update beliefs
    new_beliefs = {
        "trustworthiness": {"agent_456": 0.9}
    }
    
    semantic = semantic_manager.update_beliefs("agent_123", new_beliefs)
    
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.9


def test_update_beliefs_merges_nested_dicts(semantic_manager):
    """Test that updating beliefs merges nested dictionaries."""
    # Initialize with some beliefs
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789"])
    
    # Update with new beliefs
    new_beliefs = {
        "trustworthiness": {"agent_789": 0.2}  # Only update agent_789
    }
    
    semantic = semantic_manager.update_beliefs("agent_123", new_beliefs)
    
    # agent_456 should still have original value
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.5
    # agent_789 should have new value
    assert semantic.core_beliefs["trustworthiness"]["agent_789"] == 0.2


def test_record_personality_drift_new_agent(semantic_manager):
    """Test recording personality drift for a new agent."""
    semantic = semantic_manager.record_personality_drift(
        agent_id="agent_123",
        axis="openness",
        value=0.6,
        trigger="Successful deception",
        day=3
    )
    
    assert semantic.agent_id == "agent_123"
    assert "openness" in semantic.personality_drift
    assert len(semantic.personality_drift["openness"]) == 1
    assert semantic.personality_drift["openness"][0]["day"] == 3
    assert semantic.personality_drift["openness"][0]["value"] == 0.6
    assert semantic.personality_drift["openness"][0]["trigger"] == "Successful deception"
    assert semantic.last_updated == 3


def test_record_personality_drift_existing_agent(semantic_manager):
    """Test recording personality drift for an existing agent."""
    # Initialize semantic memory
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record drift
    semantic = semantic_manager.record_personality_drift(
        agent_id="agent_123",
        axis="neuroticism",
        value=0.7,
        trigger="Suspicion cast",
        day=2
    )
    
    assert "neuroticism" in semantic.personality_drift
    assert len(semantic.personality_drift["neuroticism"]) == 1


def test_record_multiple_drift_entries(semantic_manager):
    """Test recording multiple drift entries for same axis."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record multiple drifts
    semantic_manager.record_personality_drift("agent_123", "openness", 0.5, "Initial", 1)
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change 1", 2)
    semantic_manager.record_personality_drift("agent_123", "openness", 0.7, "Change 2", 3)
    
    # Load and verify
    semantic = semantic_manager.load_semantic_memory("agent_123")
    assert len(semantic.personality_drift["openness"]) == 3
    assert semantic.personality_drift["openness"][-1]["value"] == 0.7


def test_add_strategic_insight_new_agent(semantic_manager):
    """Test adding strategic insight for a new agent."""
    semantic = semantic_manager.add_strategic_insight(
        agent_id="agent_123",
        insight="Traitors tend to speak less in groups"
    )
    
    assert semantic.agent_id == "agent_123"
    assert len(semantic.strategic_insights) == 1
    assert "Traitors tend to speak less in groups" in semantic.strategic_insights


def test_add_strategic_insight_existing_agent(semantic_manager):
    """Test adding strategic insight for an existing agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Add insight
    semantic = semantic_manager.add_strategic_insight(
        agent_id="agent_123",
        insight="New insight"
    )
    
    assert len(semantic.strategic_insights) == 1


def test_add_multiple_insights(semantic_manager):
    """Test adding multiple strategic insights."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Add multiple insights
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.add_strategic_insight("agent_123", "Insight 2")
    semantic_manager.add_strategic_insight("agent_123", "Insight 3")
    
    # Load and verify
    semantic = semantic_manager.load_semantic_memory("agent_123")
    assert len(semantic.strategic_insights) == 3


def test_get_belief_about(semantic_manager):
    """Test getting belief about a specific agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Update trustworthiness
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.8)
    
    # Get belief
    belief = semantic_manager.get_belief_about("agent_123", "agent_456")
    
    assert belief is not None
    assert belief["trustworthiness"] == 0.8
    assert belief["role_suspicion"] is not None


def test_get_belief_about_nonexistent_agent(semantic_manager):
    """Test getting belief about a non-existent agent."""
    belief = semantic_manager.get_belief_about("agent_123", "agent_456")
    
    assert belief is None


def test_get_personality_drift(semantic_manager):
    """Test getting personality drift for an axis."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record drift
    semantic_manager.record_personality_drift("agent_123", "openness", 0.5, "Initial", 1)
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change", 2)
    
    # Get drift
    drift = semantic_manager.get_personality_drift("agent_123", "openness")
    
    assert len(drift) == 2
    assert drift[0]["day"] == 1
    assert drift[1]["day"] == 2


def test_get_personality_drift_nonexistent_axis(semantic_manager):
    """Test getting personality drift for non-existent axis."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Get drift for non-existent axis
    drift = semantic_manager.get_personality_drift("agent_123", "neuroticism")
    
    assert drift == []


def test_get_latest_personality_value(semantic_manager):
    """Test getting latest personality value for an axis."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record drift
    semantic_manager.record_personality_drift("agent_123", "openness", 0.5, "Initial", 1)
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change", 2)
    semantic_manager.record_personality_drift("agent_123", "openness", 0.7, "Final", 3)
    
    # Get latest value
    value = semantic_manager.get_latest_personality_value("agent_123", "openness")
    
    assert value == 0.7


def test_get_latest_personality_value_no_entries(semantic_manager):
    """Test getting latest personality value when no entries exist."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Get latest value for axis with no entries
    value = semantic_manager.get_latest_personality_value("agent_123", "neuroticism")
    
    assert value is None


def test_get_strategic_insights(semantic_manager):
    """Test getting strategic insights for an agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Add insights
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.add_strategic_insight("agent_123", "Insight 2")
    
    # Get insights
    insights = semantic_manager.get_strategic_insights("agent_123")
    
    assert len(insights) == 2
    assert "Insight 1" in insights
    assert "Insight 2" in insights


def test_get_strategic_insights_nonexistent_agent(semantic_manager):
    """Test getting strategic insights for non-existent agent."""
    insights = semantic_manager.get_strategic_insights("agent_123")
    
    assert insights == []


def test_update_trustworthiness(semantic_manager):
    """Test updating trustworthiness for a specific agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Update trustworthiness
    semantic = semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.9)
    
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.9


def test_update_trustworthiness_new_agent(semantic_manager):
    """Test updating trustworthiness for a new agent."""
    semantic = semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.7)
    
    assert semantic.agent_id == "agent_123"
    assert semantic.core_beliefs["trustworthiness"]["agent_456"] == 0.7


def test_update_role_suspicion(semantic_manager):
    """Test updating role suspicion for a specific agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Update suspicion
    suspicion = {
        "is_suspicious": True,
        "confidence": 0.8,
        "evidence": ["Acted nervous", "Changed story"]
    }
    
    semantic = semantic_manager.update_role_suspicion("agent_123", "agent_456", suspicion)
    
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["is_suspicious"] is True
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["confidence"] == 0.8
    assert len(semantic.core_beliefs["role_suspicions"]["agent_456"]["evidence"]) == 2


def test_update_role_suspicion_new_agent(semantic_manager):
    """Test updating role suspicion for a new agent."""
    suspicion = {
        "is_suspicious": True,
        "confidence": 0.7,
        "evidence": ["Evidence"]
    }
    
    semantic = semantic_manager.update_role_suspicion("agent_123", "agent_456", suspicion)
    
    assert semantic.agent_id == "agent_123"
    assert semantic.core_beliefs["role_suspicions"]["agent_456"]["is_suspicious"] is True


def test_get_all_trustworthiness(semantic_manager):
    """Test getting all trustworthiness levels."""
    # Initialize with multiple agents
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789"])
    
    # Update some trustworthiness
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.9)
    
    # Get all trustworthiness
    trust = semantic_manager.get_all_trustworthiness("agent_123")
    
    assert len(trust) == 2
    assert trust["agent_456"] == 0.9
    assert trust["agent_789"] == 0.5  # Default value


def test_get_all_trustworthiness_nonexistent_agent(semantic_manager):
    """Test getting all trustworthiness for non-existent agent."""
    trust = semantic_manager.get_all_trustworthiness("agent_123")
    
    assert trust == {}


def test_get_all_role_suspicions(semantic_manager):
    """Test getting all role suspicions."""
    # Initialize with multiple agents
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789"])
    
    # Update some suspicions
    suspicion = {
        "is_suspicious": True,
        "confidence": 0.8,
        "evidence": ["Evidence"]
    }
    semantic_manager.update_role_suspicion("agent_123", "agent_456", suspicion)
    
    # Get all suspicions
    suspicions = semantic_manager.get_all_role_suspicions("agent_123")
    
    assert len(suspicions) == 2
    assert suspicions["agent_456"]["is_suspicious"] is True
    assert suspicions["agent_789"]["is_suspicious"] is False  # Default value


def test_get_all_role_suspicions_nonexistent_agent(semantic_manager):
    """Test getting all role suspicions for non-existent agent."""
    suspicions = semantic_manager.get_all_role_suspicions("agent_123")
    
    assert suspicions == {}


def test_delete_semantic_memory(semantic_manager):
    """Test deleting semantic memory for an agent."""
    # Create semantic memory
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Verify it exists
    assert semantic_manager.load_semantic_memory("agent_123") is not None
    
    # Delete
    result = semantic_manager.delete_semantic_memory("agent_123")
    
    assert result is True
    
    # Verify it's deleted
    assert semantic_manager.load_semantic_memory("agent_123") is None


def test_delete_semantic_memory_nonexistent(semantic_manager):
    """Test deleting semantic memory that doesn't exist."""
    result = semantic_manager.delete_semantic_memory("agent_123")
    
    assert result is False


def test_list_agents_with_semantic_memory(semantic_manager):
    """Test listing agents with semantic memory."""
    # Create semantic memories for multiple agents
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    semantic_manager.initialize_semantic_memory("agent_456", ["agent_123"])
    semantic_manager.initialize_semantic_memory("agent_789", ["agent_123"])
    
    # List agents
    agents = semantic_manager.list_agents_with_semantic_memory()
    
    assert len(agents) == 3
    assert "agent_123" in agents
    assert "agent_456" in agents
    assert "agent_789" in agents


def test_list_agents_with_semantic_memory_empty(semantic_manager):
    """Test listing agents when no semantic memories exist."""
    agents = semantic_manager.list_agents_with_semantic_memory()
    
    assert agents == []


def test_get_memory_summary(semantic_manager):
    """Test getting memory summary for an agent."""
    # Create semantic memory with data
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789"])
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change", 2)
    
    # Get summary
    summary = semantic_manager.get_memory_summary("agent_123")
    
    assert summary is not None
    assert summary["agent_id"] == "agent_123"
    assert summary["trust_count"] == 2
    assert summary["suspicion_count"] == 2
    assert summary["drift_axes"] == ["openness"]
    assert summary["insights_count"] == 1


def test_get_memory_summary_nonexistent_agent(semantic_manager):
    """Test getting memory summary for non-existent agent."""
    summary = semantic_manager.get_memory_summary("agent_123")
    
    assert summary is None


def test_complex_workflow(semantic_manager):
    """Test a complex workflow with multiple operations."""
    # Initialize
    semantic = semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789"])
    
    # Update beliefs
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.9)
    semantic_manager.update_trustworthiness("agent_123", "agent_789", 0.3)
    
    # Add insights
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.add_strategic_insight("agent_123", "Insight 2")
    
    # Record drift
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change", 2)
    semantic_manager.record_personality_drift("agent_123", "neuroticism", 0.7, "Stress", 3)
    
    # Load and verify
    loaded = semantic_manager.load_semantic_memory("agent_123")
    assert loaded is not None
    assert loaded.core_beliefs["trustworthiness"]["agent_456"] == 0.9
    assert loaded.core_beliefs["trustworthiness"]["agent_789"] == 0.3
    assert len(loaded.strategic_insights) == 2
    assert len(loaded.personality_drift) == 2
    assert loaded.last_updated == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
