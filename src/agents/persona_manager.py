"""Persona management for agents."""

import uuid
from typing import List, Dict, Any, Optional
from src.models.agent import Agent, Persona, Role, Demographics, PersonalityTraits, CommunicationStyle
from src.storage.json_store import JSONStore


class PersonaManager:
    """Manager for agent personas."""

    def __init__(self, store: Optional[JSONStore] = None):
        """Initialize persona manager."""
        self.store = store or JSONStore()

    def create_persona(
        self,
        name: str,
        age: int,
        occupation: str,
        background: str = "",
        personality_traits: Optional[Dict[str, float]] = None,
        communication_style: Optional[Dict[str, Any]] = None,
        role: Role = Role.UNKNOWN
    ) -> Persona:
        """Create a new persona.

        Args:
            name: Agent name
            age: Agent age
            occupation: Agent occupation
            background: Agent background
            personality_traits: Dict of personality trait values
            communication_style: Dict of communication style settings
            role: Agent role

        Returns:
            Created Persona
        """
        agent_id = str(uuid.uuid4())

        # Default personality traits if not provided
        if personality_traits is None:
            personality_traits = {
                "openness": 0.5,
                "conscientiousness": 0.5,
                "extraversion": 0.5,
                "agreeableness": 0.5,
                "neuroticism": 0.5
            }

        # Default communication style if not provided
        if communication_style is None:
            communication_style = {
                "tone": "neutral",
                "tendencies": [],
                "speech_patterns": []
            }

        persona = Persona(
            agent_id=agent_id,
            name=name,
            demographics=Demographics(
                age=age,
                occupation=occupation,
                background=background
            ),
            personality_traits=PersonalityTraits(**personality_traits),
            communication_style=CommunicationStyle(**communication_style),
            role=role
        )

        return persona

    def create_agent(self, persona: Persona) -> Agent:
        """Create an agent from a persona.

        Args:
            persona: Persona to create agent from

        Returns:
            Created Agent
        """
        return Agent(persona=persona, is_alive=True, stm=[])

    def save_agent(self, agent: Agent) -> None:
        """Save agent to storage.
        
        Args:
            agent: Agent to save
        """
        self.store.save_agent(agent.persona.agent_id, agent.model_dump(mode='json'))

    def load_agent(self, agent_id: str) -> Optional[Agent]:
        """Load agent from storage.

        Args:
            agent_id: ID of agent to load

        Returns:
            Loaded Agent or None if not found
        """
        data = self.store.load_agent(agent_id)
        if data:
            return Agent(**data)
        return None

    def delete_agent(self, agent_id: str) -> bool:
        """Delete agent from storage.

        Args:
            agent_id: ID of agent to delete

        Returns:
            True if deleted, False otherwise
        """
        return self.store.delete_agent(agent_id)

    def list_agents(self) -> List[str]:
        """List all agent IDs.

        Returns:
            List of agent IDs
        """
        return self.store.list_agents()

    def assign_roles(self, agents: List[Agent], traitor_count: int) -> None:
        """Randomly assign traitor roles to agents.

        Args:
            agents: List of agents to assign roles to
            traitor_count: Number of traitors to assign
        """
        import random

        if traitor_count > len(agents):
            raise ValueError("Cannot assign more traitors than agents")

        # Select random agents to be traitors
        traitor_indices = random.sample(range(len(agents)), traitor_count)

        for i, agent in enumerate(agents):
            if i in traitor_indices:
                agent.persona.role = Role.TRAITOR
            else:
                agent.persona.role = Role.FAITHFUL

    def get_alive_agents(self, agents: List[Agent]) -> List[Agent]:
        """Get list of alive agents.

        Args:
            agents: List of all agents

        Returns:
            List of alive agents
        """
        return [agent for agent in agents if agent.is_alive]
