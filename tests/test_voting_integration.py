"""Integration tests for voting system."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.vote import Vote
from src.conversation.voting_system import VotingSystem
from src.agents.memory_manager import MemoryManager
from src.storage.json_store import JSONStore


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
def voting_system_with_mocks(mock_llm_client, memory_manager):
    """Create a VotingSystem with mocked LLM and real stores."""
    return VotingSystem(
        llm_client=mock_llm_client,
        memory_manager=memory_manager
    )


@pytest.fixture
def sample_session():
    """Create a sample session."""
    return {
        "session_id": "test_session",
        "config": {
            "num_players": 4,
            "traitor_count": 2,
            "model_budget": "cheap"
        },
        "agents": ["agent1", "agent2", "agent3", "agent4"],
        "game_state": {
            "day": 2,
            "phase": "vote",
            "alive_agents": ["agent1", "agent2", "agent3", "agent4"]
        },
        "conversations": []
    }


@pytest.fixture
def sample_agents():
    """Create sample agents."""
    agents = [
        Agent(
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
        ),
        Agent(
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
        ),
        Agent(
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
        ),
        Agent(
            persona=Persona(
                agent_id="agent4",
                name="Agent Four",
                demographics=Demographics(age=40, occupation="Job", background=""),
                personality_traits=PersonalityTraits(),
                communication_style=CommunicationStyle(),
                role=Role.TRAITOR
            ),
            is_alive=True,
            stm=[]
        )
    ]
    return agents


@pytest.mark.asyncio
async def test_full_voting_workflow(voting_system_with_mocks, sample_agents, mock_llm_client):
    """Test complete voting workflow from collection to banishment."""
    game_state = {
        "day": 2,
        "phase": "vote",
        "alive_agents": ["agent1", "agent2", "agent3", "agent4"]
    }
    
    # Set up different vote targets (agent2 gets 3 votes, agent1 gets 1)
    mock_llm_client.generate_with_context.side_effect = [
        '{"target_name": "Agent Two", "reasoning": "Agent Two seems suspicious"}',
        '{"target_name": "Agent Two", "reasoning": "Agent One is acting strange"}',
        '{"target_name": "Agent Two", "reasoning": "Agent One is too quiet"}',
        '{"target_name": "Agent Two", "reasoning": "Agent Two is hiding something"}'
    ]
    
    # Step 1: Collect ballots
    votes = await voting_system_with_mocks.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    assert len(votes) == 4
    
    # Step 2: Reveal votes
    reveals = voting_system_with_mocks.reveal_votes(votes, sample_agents)
    
    assert len(reveals) == 4
    assert all(reveal["type"] == "vote_reveal" for reveal in reveals)
    
    # Step 3: Tally votes
    banished_id = voting_system_with_mocks.tally_votes(votes)
    
    # Agent Two should be banished (2 votes)
    assert banished_id == "agent2"
    
    # Step 4: Execute banishment
    with patch.object(voting_system_with_mocks.json_store, 'load_session') as mock_load_session, \
         patch.object(voting_system_with_mocks.json_store, 'save_session') as mock_save_session, \
         patch.object(voting_system_with_mocks.json_store, 'save_agent') as mock_save_agent:
        
        mock_load_session.return_value = {
            "game_state": {
                "alive_agents": ["agent1", "agent2", "agent3", "agent4"],
                "day": 2
            }
        }
        
        result = voting_system_with_mocks.execute_banishment(
            target_id=banished_id,
            agents=sample_agents,
            session_id="test_session"
        )
        
        assert result["success"] is True
        assert result["agent_id"] == "agent2"
        assert sample_agents[1].is_alive is False
        
        # Verify session was updated
        mock_save_session.assert_called_once()
        
        # Verify agent was saved
        mock_save_agent.assert_called_once()


@pytest.mark.asyncio
async def test_voting_with_tie_breaker(voting_system_with_mocks, sample_agents, mock_llm_client):
    """Test voting with tie and random tie-breaker."""
    game_state = {
        "day": 2,
        "phase": "vote",
        "alive_agents": ["agent1", "agent2", "agent3", "agent4"]
    }
    
    # Create a tie situation
    mock_llm_client.generate_with_context.side_effect = [
        '{"target_name": "Agent Two", "reasoning": "Vote for Two"}',
        '{"target_name": "Agent One", "reasoning": "Vote for One"}',
        '{"target_name": "Agent One", "reasoning": "Vote for One"}',
        '{"target_name": "Agent Two", "reasoning": "Vote for Two"}'
    ]
    
    votes = await voting_system_with_mocks.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    assert len(votes) == 4
    
    # Tally votes - should be one of tied agents
    banished_id = voting_system_with_mocks.tally_votes(votes)
    
    # Should be either agent1 or agent2 (the tied agents)
    assert banished_id in ["agent1", "agent2"]


@pytest.mark.asyncio
async def test_voting_with_dead_agents_excluded(voting_system_with_mocks, sample_agents, mock_llm_client):
    """Test that dead agents don't participate in voting."""
    # Kill one agent
    sample_agents[0].is_alive = False
    
    game_state = {
        "day": 2,
        "phase": "vote",
        "alive_agents": ["agent2", "agent3", "agent4"]
    }
    
    mock_llm_client.generate_with_context.return_value = '{"target_name": "Agent Two", "reasoning": "Test"}'
    
    votes = await voting_system_with_mocks.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # Should only have 3 votes (alive agents only)
    assert len(votes) == 3
    
    # Dead agent should not have voted
    voter_ids = [vote.voter_id for vote in votes]
    assert "agent1" not in voter_ids


@pytest.mark.asyncio
async def test_voting_preserves_agent_state(voting_system_with_mocks, sample_agents, mock_llm_client):
    """Test that voting preserves agent state correctly."""
    game_state = {
        "day": 2,
        "phase": "vote",
        "alive_agents": ["agent1", "agent2", "agent3", "agent4"]
    }
    
    # Store initial STM sizes
    initial_stm_sizes = {agent.persona.agent_id: len(agent.stm) for agent in sample_agents}
    
    mock_llm_client.generate_with_context.return_value = '{"target_name": "Agent Two", "reasoning": "Test"}'
    
    await voting_system_with_mocks.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # STM should not be modified by voting (unlike conversations)
    for agent in sample_agents:
        assert len(agent.stm) == initial_stm_sizes[agent.persona.agent_id]


@pytest.mark.asyncio
async def test_voting_with_single_alive_agent(voting_system_with_mocks, sample_agents):
    """Test voting with only one alive agent (edge case)."""
    # Kill all but one agent
    for i in range(3):
        sample_agents[i].is_alive = False
    
    game_state = {
        "day": 2,
        "phase": "vote",
        "alive_agents": ["agent4"]
    }
    
    mock_llm_client = voting_system_with_mocks.llm_client
    mock_llm_client.generate_with_context.return_value = '{"target_name": "Agent Two", "reasoning": "Test"}'
    
    votes = await voting_system_with_mocks.collect_private_ballots(
        agents=sample_agents,
        day=2,
        game_state=game_state
    )
    
    # Should have 1 vote
    assert len(votes) == 1
    assert votes[0].voter_id == "agent4"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
