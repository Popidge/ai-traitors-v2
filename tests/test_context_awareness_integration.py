"""Integration tests for context awareness in conversations."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.models.agent import Agent, Persona, Demographics, PersonalityTraits, CommunicationStyle, Role
from src.models.conversation import Conversation, ConversationType
from src.conversation.orchestrator import ConversationOrchestrator
from src.agents.memory_manager import MemoryManager


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    client = MagicMock()
    client.generate_with_context = AsyncMock(return_value="Test response")
    return client


@pytest.fixture
def memory_manager():
    """Create a MemoryManager for testing."""
    return MemoryManager()


@pytest.fixture
def orchestrator(mock_llm_client, memory_manager):
    """Create a ConversationOrchestrator with mocked dependencies."""
    return ConversationOrchestrator(
        llm_client=mock_llm_client,
        memory_manager=memory_manager
    )


@pytest.fixture
def sample_agents():
    """Create sample agents with mixed roles."""
    agents = []
    for i in range(5):
        agent = Agent(
            persona=Persona(
                agent_id=f"agent{i}",
                name=f"Agent {i}",
                demographics=Demographics(age=30 + i, occupation="Job", background=""),
                personality_traits=PersonalityTraits(),
                communication_style=CommunicationStyle(),
                role=Role.TRAITOR if i < 2 else Role.FAITHFUL
            ),
            is_alive=True,
            stm=[]
        )
        agents.append(agent)
    return agents


@pytest.mark.asyncio
async def test_context_awareness_in_tower_conversation(orchestrator, sample_agents, mock_llm_client):
    """Test context awareness in Tower conversation."""
    # Mock episodic and semantic managers
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Past Tower discussion', 'participants': ['traitor1', 'traitor2']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create Tower conversation
            conversation = Conversation(
                conversation_id="tower_conv",
                conversation_type=ConversationType.TOWER,
                participants=["agent0", "agent1"],
                messages=[],
                status="active"
            )

            # Run Tower conversation
            messages = []
            try:
                async for msg in orchestrator.run_tower_conversation(
                    agents=sample_agents,
                    conversation=conversation,
                    rounds=1,
                    game_state={"day": 2, "phase": "tower", "alive_players": []}
                ):
                    messages.append(msg)
            except ValueError as e:
                # Expected if fewer than 2 traitors alive
                assert "At least 2 alive traitors required" in str(e)

            # Verify contextual memory retrieval was called
            # Check that location context was passed
            calls = mock_llm_client.generate_with_context.call_args_list
            for call in calls:
                args, kwargs = call
                system_prompt = args[0]
                # Verify Tower context is in prompt
                assert "Tower" in system_prompt or "CONTEXT" in system_prompt


@pytest.mark.asyncio
async def test_context_awareness_in_breakfast_conversation(orchestrator, sample_agents, mock_llm_client):
    """Test context awareness in Breakfast conversation."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'murder', 'summary': 'Previous murder', 'participants': ['victim']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create Breakfast conversation
            conversation = Conversation(
                conversation_id="breakfast_conv",
                conversation_type=ConversationType.BREAKFAST,
                participants=[a.persona.agent_id for a in sample_agents],
                messages=[],
                status="active"
            )

            # Run Breakfast conversation
            messages = []
            async for msg in orchestrator.run_breakfast_conversation(
                agents=sample_agents,
                victim_id="victim_agent",
                conversation=conversation,
                game_state={"day": 2, "phase": "breakfast", "alive_players": []}
            ):
                messages.append(msg)

            # Verify all alive agents spoke
            speakers = [msg["speaker"] for msg in messages]
            assert len(speakers) == 5  # All agents alive

            # Verify contextual memory retrieval was called
            # Check that Breakfast context is in prompts
            calls = mock_llm_client.generate_with_context.call_args_list
            for call in calls:
                args, kwargs = call
                system_prompt = args[0]
                # Verify Breakfast context is in prompt
                assert "Breakfast" in system_prompt or "CONTEXT" in system_prompt


@pytest.mark.asyncio
async def test_context_awareness_in_private_conversation(orchestrator, sample_agents, mock_llm_client):
    """Test context awareness in private 1-on-1 conversation."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Private discussion', 'participants': ['agent0', 'agent2']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create private conversation
            conversation = Conversation(
                conversation_id="private_conv",
                conversation_type=ConversationType.AGENT_AGENT,
                participants=["agent0", "agent2"],
                messages=[],
                status="active"
            )

            # Run private conversation
            messages = []
            async for msg in orchestrator.run_one_on_one(
                agent1=sample_agents[0],
                agent2=sample_agents[2],
                conversation=conversation,
                rounds=1,
                game_state={"day": 1, "phase": "breakout", "alive_players": []},
                location="Private Conversation"
            ):
                messages.append(msg)

            # Verify both agents spoke
            speakers = [msg["speaker"] for msg in messages]
            assert "agent0" in speakers
            assert "agent2" in speakers

            # Verify contextual memory retrieval was called
            # Check that Private context is in prompts
            calls = mock_llm_client.generate_with_context.call_args_list
            for call in calls:
                args, kwargs = call
                system_prompt = args[0]
                # Verify Private context is in prompt
                assert "Private Conversation" in system_prompt or "CONTEXT" in system_prompt


@pytest.mark.asyncio
async def test_context_awareness_in_round_table(orchestrator, sample_agents, mock_llm_client):
    """Test context awareness in Round Table conversation."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Round table discussion', 'participants': ['agent0', 'agent1', 'agent2']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create Round Table conversation
            conversation = Conversation(
                conversation_id="rt_conv",
                conversation_type=ConversationType.ROUND_TABLE,
                participants=[a.persona.agent_id for a in sample_agents],
                messages=[],
                status="active"
            )

            # Run Round Table conversation
            messages = []
            async for msg in orchestrator.run_round_robin(
                agents=sample_agents,
                conversation=conversation,
                rounds=1,
                game_state={"day": 1, "phase": "round_table", "alive_players": []},
                location="Round Table"
            ):
                messages.append(msg)

            # Verify all agents spoke
            speakers = [msg["speaker"] for msg in messages]
            assert len(speakers) == 5

            # Verify contextual memory retrieval was called
            # Check that Round Table context is in prompts
            calls = mock_llm_client.generate_with_context.call_args_list
            for call in calls:
                args, kwargs = call
                system_prompt = args[0]
                # Verify Round Table context is in prompt
                assert "Round Table" in system_prompt or "CONTEXT" in system_prompt


@pytest.mark.asyncio
async def test_context_awareness_with_no_episodic_memory(orchestrator, sample_agents, memory_manager):
    """Test context awareness when agent has no episodic memories."""
    # Add STM messages
    memory_manager.add_message(sample_agents[0], "agent1", "Hello", "conv1")

    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create conversation
            conversation = Conversation(
                conversation_id="conv1",
                conversation_type=ConversationType.ROUND_TABLE,
                participants=["agent0", "agent1"],
                messages=[],
                status="active"
            )

            # Run conversation
            messages = []
            async for msg in orchestrator.run_round_robin(
                agents=[sample_agents[0], sample_agents[1]],
                conversation=conversation,
                rounds=1,
                game_state={"day": 1, "phase": "round_table", "alive_players": []},
                location="Round Table"
            ):
                messages.append(msg)

            # Verify conversation completed successfully
            assert len(messages) > 0
            # Should still have STM in prompt
            assert mock_episodic.retrieve_relevant.called


@pytest.mark.asyncio
async def test_context_awareness_with_no_semantic_memory(orchestrator, sample_agents):
    """Test context awareness when agent has no semantic memory."""
    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Past conversation', 'participants': []}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create conversation
            conversation = Conversation(
                conversation_id="conv1",
                conversation_type=ConversationType.ROUND_TABLE,
                participants=["agent0", "agent1"],
                messages=[],
                status="active"
            )

            # Run conversation
            messages = []
            async for msg in orchestrator.run_round_robin(
                agents=[sample_agents[0], sample_agents[1]],
                conversation=conversation,
                rounds=1,
                game_state={"day": 1, "phase": "round_table", "alive_players": []},
                location="Round Table"
            ):
                messages.append(msg)

            # Verify conversation completed successfully
            assert len(messages) > 0
            # Should still have episodic in prompt
            assert mock_episodic.retrieve_relevant.called


@pytest.mark.asyncio
async def test_context_awareness_with_dead_agents(orchestrator, sample_agents):
    """Test context awareness with dead agents - alive agents can access memories of dead agents."""
    # Kill some agents
    sample_agents[0].is_alive = False
    sample_agents[2].is_alive = False

    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Discussion with dead agent', 'participants': ['agent0']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=None)

            # Create conversation
            conversation = Conversation(
                conversation_id="conv1",
                conversation_type=ConversationType.ROUND_TABLE,
                participants=[a.persona.agent_id for a in sample_agents],
                messages=[],
                status="active"
            )

            # Run conversation
            messages = []
            async for msg in orchestrator.run_round_robin(
                agents=sample_agents,
                conversation=conversation,
                rounds=1,
                game_state={"day": 2, "phase": "round_table", "alive_players": []},
                location="Round Table"
            ):
                messages.append(msg)

            # Verify only alive agents spoke
            speakers = [msg["speaker"] for msg in messages]
            assert "agent0" not in speakers  # Dead
            assert "agent2" not in speakers  # Dead
            assert "agent1" in speakers  # Alive
            assert "agent3" in speakers  # Alive
            assert "agent4" in speakers  # Alive

            # Verify episodic retrieval includes memories about dead agents
            assert mock_episodic.retrieve_relevant.called


@pytest.mark.asyncio
async def test_context_awareness_all_memory_tiers_present(orchestrator, sample_agents, memory_manager):
    """Test context awareness when agent has all three memory tiers."""
    # Add STM messages
    memory_manager.add_message(sample_agents[0], "agent1", "Hello", "conv1")
    memory_manager.add_message(sample_agents[0], "agent2", "Hi", "conv1")

    with patch('src.agents.episodic_memory_manager.EpisodicMemoryManager') as MockEpisodic:
        with patch('src.agents.semantic_memory_manager.SemanticMemoryManager') as MockSemantic:
            from src.models.memory import SemanticMemory

            mock_episodic = MockEpisodic.return_value
            mock_episodic.retrieve_relevant = AsyncMock(return_value=[
                {'day_number': 1, 'memory_type': 'conversation', 'summary': 'Past discussion', 'participants': ['agent1', 'agent2']}
            ])
            mock_episodic.close = MagicMock()

            mock_semantic = MockSemantic.return_value
            mock_semantic.load_semantic_memory = MagicMock(return_value=SemanticMemory(
                agent_id="agent0",
                core_beliefs={
                    'trustworthiness': {'agent1': 0.8, 'agent2': 0.3},
                    'role_suspicions': {
                        'agent1': {'is_suspicious': False, 'confidence': 0.0, 'evidence': []},
                        'agent2': {'is_suspicious': True, 'confidence': 0.7, 'evidence': ['suspicious']}
                    }
                },
                personality_drift={},
                strategic_insights=['Agent2 is suspicious'],
                last_updated=1
            ))

            # Create conversation
            conversation = Conversation(
                conversation_id="conv1",
                conversation_type=ConversationType.ROUND_TABLE,
                participants=["agent0", "agent1", "agent2"],
                messages=[],
                status="active"
            )

            # Run conversation
            messages = []
            async for msg in orchestrator.run_round_robin(
                agents=[sample_agents[0], sample_agents[1], sample_agents[2]],
                conversation=conversation,
                rounds=1,
                game_state={"day": 1, "phase": "round_table", "alive_players": []},
                location="Round Table"
            ):
                messages.append(msg)

            # Verify all three tiers were retrieved
            assert mock_episodic.retrieve_relevant.called
            assert mock_semantic.load_semantic_memory.called

            # Verify conversation completed successfully
            assert len(messages) == 3

