"""Tests for VotingSystem functionality."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.vote import Vote
from src.conversation.voting_system import VotingSystem
from src.agents.memory_manager import MemoryManager


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    client = MagicMock()
    client.generate_with_context = AsyncMock(return_value='{"target_name": "Agent Two", "reasoning": "They seem suspicious"}')
    return client


@pytest.fixture
def memory_manager():
    """Create a MemoryManager for testing."""
    return MemoryManager()


@pytest.fixture
def mock_sqlite_store():
    """Create a mock SQLite store."""
    store = MagicMock()
    store.store_vote = MagicMock()
    return store


@pytest.fixture
def mock_json_store():
    """Create a mock JSON store."""
    store = MagicMock()
    store.save_agent = MagicMock()
    store.load_session = MagicMock()
    store.save_session = MagicMock()
    return store


@pytest.fixture
def voting_system(mock_llm_client, memory_manager, mock_sqlite_store, mock_json_store):
    """Create a VotingSystem with mocked dependencies."""
    return VotingSystem(
        llm_client=mock_llm_client,
        memory_manager=memory_manager,
        sqlite_store=mock_sqlite_store,
        json_store=mock_json_store
    )


@pytest.fixture
def sample_agents():
    """Create sample agents for voting."""
    agent1 = Agent(
        persona=Persona(
            agent_id="agent1",
            name="Agent One",
            demographics=Demographics(age=30, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )
    agent2 = Agent(
        persona=Persona(
            agent_id="agent2",
            name="Agent Two",
            demographics=Demographics(age=25, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.FAITHFUL
        ),
        is_alive=True,
        stm=[]
    )
    agent3 = Agent(
        persona=Persona(
            agent_id="agent3",
            name="Agent Three",
            demographics=Demographics(age=35, occupation="Job", background=""),
            personality_traits=PersonalityTraits(),
            communication_style=CommunicationStyle(),
            role=Role.TRAITOR
        ),
        is_alive=True,
        stm=[]
    )
    return [agent1, agent2, agent3]


@pytest.mark.asyncio
async def test_collect_private_ballots(voting_system, sample_agents, mock_llm_client, mock_sqlite_store):
    """Test collecting private ballots from alive agents."""
    game_state = {"day": 2, "phase": "vote", "alive_agents": ["agent1", "agent2", "agent3"]}
    
    # Set up different responses for each agent
    mock_llm_client.generate_with_context.side_effect = [
        '{"target_name": "Agent Two", "reasoning": "Agent Two seems suspicious"}',
        '{"target_name": "Agent One", "reasoning": "Agent One is acting strange"}',
        '{"target_name": "Agent One", "reasoning": "Agent One is too quiet"}'
    ]
    
    votes = await voting_system.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # Should have 3 votes (one per alive agent)
    assert len(votes) == 3
    
    # Check vote structure
    assert all(isinstance(vote, Vote) for vote in votes)
    assert all(vote.day_number == 2 for vote in votes)
    
    # Check that store_vote was called for each vote
    assert mock_sqlite_store.store_vote.call_count == 3


@pytest.mark.asyncio
async def test_collect_ballots_filters_dead_agents(voting_system, sample_agents, mock_llm_client):
    """Test that dead agents don't vote."""
    # Kill one agent
    sample_agents[0].is_alive = False
    
    game_state = {"day": 2, "phase": "vote", "alive_agents": ["agent2", "agent3"]}
    mock_llm_client.generate_with_context.return_value = '{"target_name": "Agent Two", "reasoning": "Test"}'
    
    votes = await voting_system.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # Should only have 2 votes (alive agents only)
    assert len(votes) == 2
    
    # Dead agent should not have voted
    voter_ids = [vote.voter_id for vote in votes]
    assert "agent1" not in voter_ids
    assert "agent2" in voter_ids
    assert "agent3" in voter_ids


@pytest.mark.asyncio
async def test_collect_ballots_with_no_alive_agents(voting_system, sample_agents):
    """Test collecting ballots with no alive agents."""
    # Kill all agents
    for agent in sample_agents:
        agent.is_alive = False
    
    game_state = {"day": 2, "phase": "vote", "alive_agents": []}
    
    votes = await voting_system.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # Should have no votes
    assert len(votes) == 0


def test_parse_vote_response_with_json(voting_system, sample_agents):
    """Test parsing JSON vote response."""
    response = '{"target_name": "Agent Two", "reasoning": "They seem suspicious"}'
    
    result = voting_system._parse_vote_response(response, sample_agents[0], sample_agents)
    
    assert result["target_id"] == "agent2"
    assert "suspicious" in result["reasoning"].lower()


def test_parse_vote_response_with_text_fallback(voting_system, sample_agents):
    """Test parsing text vote response (fallback)."""
    response = "I think Agent Two is suspicious because they've been quiet lately."
    
    result = voting_system._parse_vote_response(response, sample_agents[0], sample_agents)
    
    assert result["target_id"] == "agent2"
    assert "quiet" in result["reasoning"].lower()


def test_parse_vote_response_random_fallback(voting_system, sample_agents):
    """Test random fallback when no valid target found."""
    response = '{"target_name": "Unknown Agent", "reasoning": "Test"}'
    
    result = voting_system._parse_vote_response(response, sample_agents[0], sample_agents)
    
    # Should pick a random eligible target (not self)
    assert result["target_id"] != "agent1"
    assert result["target_id"] in ["agent2", "agent3"]


def test_reveal_votes(voting_system, sample_agents):
    """Test revealing votes in round-robin fashion."""
    votes = [
        Vote(day_number=1, voter_id="agent1", target_id="agent2", reasoning="Reason 1"),
        Vote(day_number=1, voter_id="agent2", target_id="agent1", reasoning="Reason 2"),
        Vote(day_number=1, voter_id="agent3", target_id="agent1", reasoning="Reason 3")
    ]
    
    reveals = voting_system.reveal_votes(votes, sample_agents)
    
    # Should have 3 reveals
    assert len(reveals) == 3
    
    # Check reveal structure
    assert all(reveal["type"] == "vote_reveal" for reveal in reveals)
    assert all("voter_name" in reveal for reveal in reveals)
    assert all("target_name" in reveal for reveal in reveals)
    assert all("reasoning" in reveal for reveal in reveals)
    
    # Check names are mapped correctly
    voter_names = [reveal["voter_name"] for reveal in reveals]
    assert "Agent One" in voter_names
    assert "Agent Two" in voter_names
    assert "Agent Three" in voter_names


def test_tally_votes_with_majority(voting_system):
    """Test tallying votes with clear majority."""
    votes = [
        Vote(day_number=1, voter_id="agent1", target_id="agent2", reasoning=""),
        Vote(day_number=1, voter_id="agent2", target_id="agent3", reasoning=""),
        Vote(day_number=1, voter_id="agent3", target_id="agent2", reasoning="")
    ]
    
    # agent2 gets 2 votes, agent3 gets 1
    result = voting_system.tally_votes(votes)
    
    assert result == "agent2"


def test_tally_votes_with_tie(voting_system):
    """Test tallying votes with tie."""
    votes = [
        Vote(day_number=1, voter_id="agent1", target_id="agent2", reasoning=""),
        Vote(day_number=1, voter_id="agent2", target_id="agent3", reasoning=""),
        Vote(day_number=1, voter_id="agent3", target_id="agent2", reasoning=""),
        Vote(day_number=1, voter_id="agent4", target_id="agent1", reasoning="")
    ]
    
    # agent2 and agent3 both get 2 votes (tie)
    # Result should be one of them (random)
    result = voting_system.tally_votes(votes)
    
    assert result in ["agent2", "agent3"]


def test_tally_votes_with_empty_list(voting_system):
    """Test tallying votes with empty list."""
    result = voting_system.tally_votes([])
    
    assert result is None


def test_execute_banishment(voting_system, sample_agents, mock_json_store):
    """Test executing banishment."""
    mock_json_store.load_session.return_value = {
        "game_state": {
            "alive_agents": ["agent1", "agent2", "agent3"],
            "day": 1
        }
    }
    
    result = voting_system.execute_banishment(
        target_id="agent2",
        agents=sample_agents,
        session_id="test_session"
    )
    
    # Check result
    assert result["success"] is True
    assert result["agent_id"] == "agent2"
    assert result["agent_name"] == "Agent Two"
    assert "banished" in result["message"].lower()
    
    # Check agent is marked dead
    assert sample_agents[1].is_alive is False
    
    # Check save_agent was called
    mock_json_store.save_agent.assert_called_once()


def test_execute_banishment_with_nonexistent_agent(voting_system, sample_agents, mock_json_store):
    """Test executing banishment with non-existent agent."""
    result = voting_system.execute_banishment(
        target_id="nonexistent",
        agents=sample_agents,
        session_id="test_session"
    )
    
    # Check result
    assert result["success"] is False
    assert "not found" in result["message"].lower()


def test_get_vote_summary(voting_system, sample_agents):
    """Test generating vote summary."""
    votes = [
        Vote(day_number=1, voter_id="agent1", target_id="agent2", reasoning="Reason 1"),
        Vote(day_number=1, voter_id="agent2", target_id="agent1", reasoning="Reason 2"),
        Vote(day_number=1, voter_id="agent3", target_id="agent2", reasoning="Reason 3")
    ]
    
    summary = voting_system.get_vote_summary(votes, sample_agents)
    
    # Check summary structure
    assert summary["total_votes"] == 3
    assert "vote_breakdown" in summary
    assert "banished_agent" in summary
    
    # Check vote breakdown
    breakdown = summary["vote_breakdown"]
    assert len(breakdown) == 2  # agent2 and agent1 received votes
    
    # Check banished agent (agent2 got 2 votes)
    assert summary["banished_agent"]["agent_id"] == "agent2"
    assert summary["banished_agent"]["agent_name"] == "Agent Two"


def test_get_vote_summary_with_no_votes(voting_system, sample_agents):
    """Test generating vote summary with no votes."""
    summary = voting_system.get_vote_summary([], sample_agents)
    
    assert summary["total_votes"] == 0
    assert summary["vote_breakdown"] == []
    assert summary["banished_agent"] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
