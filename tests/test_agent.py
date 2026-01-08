"""Tests for agent models and management."""

import pytest
from src.models.agent import Agent, Persona, Role, Demographics, PersonalityTraits, CommunicationStyle
from src.agents.persona_manager import PersonaManager


def test_create_persona():
    """Test creating a persona."""
    persona = Persona(
        agent_id="test_001",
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
        role=Role.UNKNOWN
    )

    assert persona.agent_id == "test_001"
    assert persona.name == "Test Agent"
    assert persona.demographics.age == 30
    assert persona.personality_traits.openness == 0.5
    assert persona.role == Role.UNKNOWN


def test_create_agent():
    """Test creating an agent from a persona."""
    persona = Persona(
        agent_id="test_002",
        name="Test Agent 2",
        demographics=Demographics(
            age=25,
            occupation="Test Job 2",
            background="Test background 2"
        ),
        personality_traits=PersonalityTraits(),
        communication_style=CommunicationStyle(),
        role=Role.UNKNOWN
    )

    agent = Agent(persona=persona, is_alive=True, stm=[])

    assert agent.persona.agent_id == "test_002"
    assert agent.is_alive is True
    assert agent.stm == []


def test_persona_manager_create():
    """Test PersonaManager creating a persona."""
    manager = PersonaManager()

    persona = manager.create_persona(
        name="Test Agent",
        age=30,
        occupation="Test Job",
        background="Test background"
    )

    assert persona.name == "Test Agent"
    assert persona.demographics.age == 30
    assert persona.agent_id is not None  # Should have a UUID


def test_persona_manager_create_agent():
    """Test PersonaManager creating an agent."""
    manager = PersonaManager()

    persona = manager.create_persona(
        name="Test Agent",
        age=30,
        occupation="Test Job"
    )

    agent = manager.create_agent(persona)

    assert agent.persona.agent_id == persona.agent_id
    assert agent.is_alive is True
    assert agent.stm == []


def test_assign_roles():
    """Test role assignment to agents."""
    manager = PersonaManager()

    agents = []
    for i in range(5):
        persona = manager.create_persona(
            name=f"Agent {i}",
            age=30,
            occupation="Test Job"
        )
        agent = manager.create_agent(persona)
        agents.append(agent)

    # Assign 2 traitors
    manager.assign_roles(agents, traitor_count=2)

    traitors = [a for a in agents if a.persona.role == Role.TRAITOR]
    faithfuls = [a for a in agents if a.persona.role == Role.FAITHFUL]

    assert len(traitors) == 2
    assert len(faithfuls) == 3


def test_get_alive_agents():
    """Test filtering alive agents."""
    manager = PersonaManager()

    agents = []
    for i in range(3):
        persona = manager.create_persona(
            name=f"Agent {i}",
            age=30,
            occupation="Test Job"
        )
        agent = manager.create_agent(persona)
        agents.append(agent)

    # Kill one agent
    agents[1].is_alive = False

    alive = manager.get_alive_agents(agents)

    assert len(alive) == 2
    assert alive[0].persona.name == "Agent 0"
    assert alive[1].persona.name == "Agent 2"
