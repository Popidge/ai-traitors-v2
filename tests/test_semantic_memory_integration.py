"""Integration tests for semantic memory system."""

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


def test_full_workflow_initialization_to_storage(semantic_manager):
    """Test full workflow from initialization to storage."""
    # Initialize semantic memory
    other_agents = ["agent_456", "agent_789", "agent_999"]
    semantic = semantic_manager.initialize_semantic_memory("agent_123", other_agents)
    
    # Verify initialization
    assert semantic.agent_id == "agent_123"
    assert len(semantic.core_beliefs["trustworthiness"]) == 3
    assert all(v == 0.5 for v in semantic.core_beliefs["trustworthiness"].values())
    
    # Verify persistence by loading from new manager instance
    new_manager = SemanticMemoryManager(store=semantic_manager.store)
    loaded = new_manager.load_semantic_memory("agent_123")
    
    assert loaded is not None
    assert loaded.agent_id == "agent_123"
    assert len(loaded.core_beliefs["trustworthiness"]) == 3


def test_full_workflow_multiple_agents(semantic_manager):
    """Test workflow with multiple agents having semantic memories."""
    # Initialize semantic memories for multiple agents
    agents = ["agent_123", "agent_456", "agent_789"]
    other_agents = [a for a in agents if a != "agent_123"]
    
    for agent_id in agents:
        others = [a for a in agents if a != agent_id]
        semantic_manager.initialize_semantic_memory(agent_id, others)
    
    # Update beliefs for each agent
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.9)
    semantic_manager.update_trustworthiness("agent_123", "agent_789", 0.3)
    semantic_manager.update_trustworthiness("agent_456", "agent_123", 0.7)
    semantic_manager.update_trustworthiness("agent_789", "agent_123", 0.8)
    
    # Verify all agents have semantic memory
    all_agents = semantic_manager.list_agents_with_semantic_memory()
    assert len(all_agents) == 3
    assert all(agent in all_agents for agent in agents)
    
    # Verify beliefs are correct
    agent_123_beliefs = semantic_manager.get_all_trustworthiness("agent_123")
    assert agent_123_beliefs["agent_456"] == 0.9
    assert agent_123_beliefs["agent_789"] == 0.3


def test_full_workflow_personality_drift_tracking(semantic_manager):
    """Test tracking personality drift over multiple days."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record drift over multiple days
    drift_entries = [
        {"day": 1, "axis": "openness", "value": 0.5, "trigger": "Initial"},
        {"day": 2, "axis": "openness", "value": 0.55, "trigger": "Minor change"},
        {"day": 3, "axis": "openness", "value": 0.6, "trigger": "Successful deception"},
        {"day": 4, "axis": "openness", "value": 0.7, "trigger": "Traitor revelation"},
        {"day": 5, "axis": "openness", "value": 0.75, "trigger": "Final change"}
    ]
    
    for entry in drift_entries:
        semantic_manager.record_personality_drift(
            agent_id="agent_123",
            axis=entry["axis"],
            value=entry["value"],
            trigger=entry["trigger"],
            day=entry["day"]
        )
    
    # Verify drift history
    drift = semantic_manager.get_personality_drift("agent_123", "openness")
    assert len(drift) == 5
    
    # Verify order and values
    for i, entry in enumerate(drift_entries):
        assert drift[i]["day"] == entry["day"]
        assert drift[i]["value"] == entry["value"]
        assert drift[i]["trigger"] == entry["trigger"]
    
    # Verify latest value
    latest = semantic_manager.get_latest_personality_value("agent_123", "openness")
    assert latest == 0.75


def test_full_workflow_multiple_axes_drift(semantic_manager):
    """Test tracking drift across multiple personality axes."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Record drift for multiple axes
    axes_data = {
        "openness": [
            {"day": 1, "value": 0.5, "trigger": "Initial"},
            {"day": 3, "value": 0.6, "trigger": "Change"}
        ],
        "neuroticism": [
            {"day": 2, "value": 0.4, "trigger": "Stress"},
            {"day": 4, "value": 0.5, "trigger": "Suspicion"}
        ],
        "conscientiousness": [
            {"day": 1, "value": 0.6, "trigger": "Initial"},
            {"day": 5, "value": 0.7, "trigger": "Success"}
        ]
    }
    
    for axis, entries in axes_data.items():
        for entry in entries:
            semantic_manager.record_personality_drift(
                agent_id="agent_123",
                axis=axis,
                value=entry["value"],
                trigger=entry["trigger"],
                day=entry["day"]
            )
    
    # Verify all axes have drift
    summary = semantic_manager.get_memory_summary("agent_123")
    assert len(summary["drift_axes"]) == 3
    assert "openness" in summary["drift_axes"]
    assert "neuroticism" in summary["drift_axes"]
    assert "conscientiousness" in summary["drift_axes"]
    
    # Verify each axis has correct number of entries
    for axis, entries in axes_data.items():
        drift = semantic_manager.get_personality_drift("agent_123", axis)
        assert len(drift) == len(entries)


def test_full_workflow_strategic_insights_accumulation(semantic_manager):
    """Test accumulating strategic insights over time."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Add insights over time
    insights = [
        "Traitors tend to speak less in large groups",
        "Faithful agents are more likely to accuse early",
        "Tower conversations are critical for traitor coordination",
        "Breakfast reveals create tension",
        "Voting patterns reveal alliances"
    ]
    
    for insight in insights:
        semantic_manager.add_strategic_insight("agent_123", insight)
    
    # Verify all insights are stored
    stored_insights = semantic_manager.get_strategic_insights("agent_123")
    assert len(stored_insights) == len(insights)
    
    for insight in insights:
        assert insight in stored_insights
    
    # Verify insights count in summary
    summary = semantic_manager.get_memory_summary("agent_123")
    assert summary["insights_count"] == len(insights)


def test_full_workflow_belief_evolution(semantic_manager):
    """Test evolution of beliefs over multiple interactions."""
    # Initialize
    other_agents = ["agent_456", "agent_789"]
    semantic_manager.initialize_semantic_memory("agent_123", other_agents)
    
    # Simulate belief evolution through interactions
    interactions = [
        {"target": "agent_456", "trust": 0.6, "day": 1},
        {"target": "agent_456", "trust": 0.7, "day": 2},
        {"target": "agent_456", "trust": 0.8, "day": 3},
        {"target": "agent_456", "trust": 0.9, "day": 4},
        {"target": "agent_789", "trust": 0.4, "day": 1},
        {"target": "agent_789", "trust": 0.3, "day": 2},
        {"target": "agent_789", "trust": 0.2, "day": 3}
    ]
    
    for interaction in interactions:
        semantic_manager.update_trustworthiness(
            agent_id="agent_123",
            target_id=interaction["target"],
            trust_level=interaction["trust"]
        )
    
    # Verify final beliefs
    beliefs = semantic_manager.get_all_trustworthiness("agent_123")
    assert beliefs["agent_456"] == 0.9
    assert beliefs["agent_789"] == 0.2


def test_full_workflow_role_suspicion_tracking(semantic_manager):
    """Test tracking role suspicions over time."""
    # Initialize
    other_agents = ["agent_456", "agent_789"]
    semantic_manager.initialize_semantic_memory("agent_123", other_agents)
    
    # Update suspicions
    suspicion_456 = {
        "is_suspicious": True,
        "confidence": 0.7,
        "evidence": ["Acted nervous", "Changed story"]
    }
    
    suspicion_789 = {
        "is_suspicious": False,
        "confidence": 0.2,
        "evidence": []
    }
    
    semantic_manager.update_role_suspicion("agent_123", "agent_456", suspicion_456)
    semantic_manager.update_role_suspicion("agent_123", "agent_789", suspicion_789)
    
    # Verify suspicions
    all_suspicions = semantic_manager.get_all_role_suspicions("agent_123")
    assert all_suspicions["agent_456"]["is_suspicious"] is True
    assert all_suspicions["agent_456"]["confidence"] == 0.7
    assert len(all_suspicions["agent_456"]["evidence"]) == 2
    
    assert all_suspicions["agent_789"]["is_suspicious"] is False
    assert all_suspicions["agent_789"]["confidence"] == 0.2


def test_full_workflow_cross_agent_beliefs(semantic_manager):
    """Test that agents have different beliefs about each other."""
    # Initialize multiple agents
    agents = ["agent_123", "agent_456", "agent_789"]
    
    for agent_id in agents:
        others = [a for a in agents if a != agent_id]
        semantic_manager.initialize_semantic_memory(agent_id, others)
    
    # Each agent has different beliefs
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.9)
    semantic_manager.update_trustworthiness("agent_123", "agent_789", 0.3)
    
    semantic_manager.update_trustworthiness("agent_456", "agent_123", 0.7)
    semantic_manager.update_trustworthiness("agent_456", "agent_789", 0.8)
    
    semantic_manager.update_trustworthiness("agent_789", "agent_123", 0.4)
    semantic_manager.update_trustworthiness("agent_789", "agent_456", 0.6)
    
    # Verify each agent has independent beliefs
    agent_123_beliefs = semantic_manager.get_all_trustworthiness("agent_123")
    agent_456_beliefs = semantic_manager.get_all_trustworthiness("agent_456")
    agent_789_beliefs = semantic_manager.get_all_trustworthiness("agent_789")
    
    # agent_123's beliefs
    assert agent_123_beliefs["agent_456"] == 0.9
    assert agent_123_beliefs["agent_789"] == 0.3
    
    # agent_456's beliefs (different from agent_123)
    assert agent_456_beliefs["agent_123"] == 0.7
    assert agent_456_beliefs["agent_789"] == 0.8
    
    # agent_789's beliefs (different from both)
    assert agent_789_beliefs["agent_123"] == 0.4
    assert agent_789_beliefs["agent_456"] == 0.6


def test_full_workflow_persistence_across_sessions(semantic_manager):
    """Test that semantic memory persists across manager instances."""
    # Create semantic memory in first session
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    semantic_manager.add_strategic_insight("agent_123", "Test insight")
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change", 2)
    
    # Create new manager instance (simulating new session)
    new_manager = SemanticMemoryManager(store=semantic_manager.store)
    
    # Load and verify data persists
    loaded = new_manager.load_semantic_memory("agent_123")
    assert loaded is not None
    assert len(loaded.strategic_insights) == 1
    assert "openness" in loaded.personality_drift
    
    # Verify we can continue operations
    new_manager.add_strategic_insight("agent_123", "New insight")
    new_manager.record_personality_drift("agent_123", "openness", 0.7, "More change", 3)
    
    # Load again and verify
    final = new_manager.load_semantic_memory("agent_123")
    assert len(final.strategic_insights) == 2
    assert len(final.personality_drift["openness"]) == 2


def test_full_workflow_deletion_and_recreation(semantic_manager):
    """Test deleting and recreating semantic memory."""
    # Create semantic memory
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.add_strategic_insight("agent_123", "Insight 2")
    
    # Verify it exists
    assert semantic_manager.load_semantic_memory("agent_123") is not None
    
    # Delete
    result = semantic_manager.delete_semantic_memory("agent_123")
    assert result is True
    
    # Verify it's deleted
    assert semantic_manager.load_semantic_memory("agent_123") is None
    
    # Recreate
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    loaded = semantic_manager.load_semantic_memory("agent_123")
    
    # Should have default values, not old data
    assert loaded is not None
    assert len(loaded.strategic_insights) == 0
    assert loaded.personality_drift == {}


def test_full_workflow_memory_summary_accuracy(semantic_manager):
    """Test that memory summary accurately reflects state."""
    # Create semantic memory with various data
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456", "agent_789", "agent_999"])
    
    # Add insights
    semantic_manager.add_strategic_insight("agent_123", "Insight 1")
    semantic_manager.add_strategic_insight("agent_123", "Insight 2")
    semantic_manager.add_strategic_insight("agent_123", "Insight 3")
    
    # Record drift for multiple axes
    semantic_manager.record_personality_drift("agent_123", "openness", 0.6, "Change 1", 2)
    semantic_manager.record_personality_drift("agent_123", "neuroticism", 0.7, "Change 2", 3)
    semantic_manager.record_personality_drift("agent_123", "conscientiousness", 0.8, "Change 3", 4)
    
    # Get summary
    summary = semantic_manager.get_memory_summary("agent_123")
    
    # Verify summary accuracy
    assert summary["agent_id"] == "agent_123"
    assert summary["trust_count"] == 3  # Three other agents
    assert summary["suspicion_count"] == 3  # Three other agents
    assert len(summary["drift_axes"]) == 3  # Three axes with drift
    assert summary["insights_count"] == 3  # Three insights


def test_full_workflow_complex_game_scenario(semantic_manager):
    """Test a complex game scenario with multiple agents and interactions."""
    # Setup: 5 agents
    agents = ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"]
    
    for agent_id in agents:
        others = [a for a in agents if a != agent_id]
        semantic_manager.initialize_semantic_memory(agent_id, others)
    
    # Day 1: Initial interactions
    semantic_manager.update_trustworthiness("agent_1", "agent_2", 0.6)
    semantic_manager.update_trustworthiness("agent_1", "agent_3", 0.4)
    semantic_manager.add_strategic_insight("agent_1", "Day 1: agent_2 seems trustworthy")
    
    # Day 2: Suspicion arises
    semantic_manager.update_trustworthiness("agent_1", "agent_2", 0.7)
    semantic_manager.record_personality_drift("agent_1", "neuroticism", 0.6, "Suspicion", 2)
    semantic_manager.add_strategic_insight("agent_1", "Day 2: agent_2's behavior changed")
    
    # Day 3: Tower phase (traitors coordinate)
    semantic_manager.update_trustworthiness("agent_2", "agent_4", 0.9)
    semantic_manager.add_strategic_insight("agent_2", "Day 3: agent_4 is fellow traitor")
    
    # Day 4: Breakfast (murder revealed)
    semantic_manager.update_trustworthiness("agent_3", "agent_5", 0.3)
    semantic_manager.record_personality_drift("agent_3", "openness", 0.7, "Traitor revealed", 4)
    
    # Verify agent_1's state
    agent_1_summary = semantic_manager.get_memory_summary("agent_1")
    assert agent_1_summary["insights_count"] == 2
    assert agent_1_summary["drift_axes"] == ["neuroticism"]
    
    # Verify agent_2's state
    agent_2_beliefs = semantic_manager.get_all_trustworthiness("agent_2")
    assert agent_2_beliefs["agent_4"] == 0.9
    
    # Verify agent_3's state
    agent_3_beliefs = semantic_manager.get_belief_about("agent_3", "agent_5")
    assert agent_3_beliefs["trustworthiness"] == 0.3
    
    # Verify all agents have semantic memory
    all_agents = semantic_manager.list_agents_with_semantic_memory()
    assert len(all_agents) == 5


def test_full_workflow_duplicate_insight_prevention(semantic_manager):
    """Test that duplicate insights are not added."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Add same insight multiple times
    insight = "Traitors tend to speak less in groups"
    semantic_manager.add_strategic_insight("agent_123", insight)
    semantic_manager.add_strategic_insight("agent_123", insight)
    semantic_manager.add_strategic_insight("agent_123", insight)
    
    # Verify only one instance
    insights = semantic_manager.get_strategic_insights("agent_123")
    assert len(insights) == 1
    assert insight in insights


def test_full_workflow_belief_about_specific_agent(semantic_manager):
    """Test getting belief about a specific agent."""
    # Initialize
    semantic_manager.initialize_semantic_memory("agent_123", ["agent_456"])
    
    # Update both trustworthiness and suspicion
    semantic_manager.update_trustworthiness("agent_123", "agent_456", 0.8)
    
    suspicion = {
        "is_suspicious": True,
        "confidence": 0.7,
        "evidence": ["Acted nervous"]
    }
    semantic_manager.update_role_suspicion("agent_123", "agent_456", suspicion)
    
    # Get belief about agent_456
    belief = semantic_manager.get_belief_about("agent_123", "agent_456")
    
    assert belief is not None
    assert belief["trustworthiness"] == 0.8
    assert belief["role_suspicion"]["is_suspicious"] is True
    assert belief["role_suspicion"]["confidence"] == 0.7
    assert len(belief["role_suspicion"]["evidence"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
