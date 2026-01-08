"""Semantic memory management for agents."""

from typing import List, Dict, Any, Optional
from src.models.memory import SemanticMemory
from src.storage.json_store import JSONStore
from src.config import config


class SemanticMemoryManager:
    """Manager for agent semantic memory (beliefs, personality drift, insights)."""

    def __init__(self, store: Optional[JSONStore] = None):
        """Initialize semantic memory manager.
        
        Args:
            store: JSON store instance. If None, creates default.
        """
        self.store = store or JSONStore()

    def load_semantic_memory(self, agent_id: str) -> Optional[SemanticMemory]:
        """Load semantic memory for an agent.
        
        Args:
            agent_id: ID of the agent to load memory for
            
        Returns:
            SemanticMemory object or None if not found
        """
        data = self.store.load_semantic_memory(agent_id)
        if data is None:
            return None
        
        try:
            return SemanticMemory(**data)
        except Exception as e:
            # Log error and return None if data is invalid
            print(f"Error loading semantic memory for {agent_id}: {e}")
            return None

    def save_semantic_memory(self, semantic: SemanticMemory) -> None:
        """Save semantic memory for an agent.
        
        Args:
            semantic: SemanticMemory object to save
        """
        data = semantic.model_dump()
        self.store.save_semantic_memory(semantic.agent_id, data)

    def initialize_semantic_memory(
        self,
        agent_id: str,
        other_agent_ids: List[str]
    ) -> SemanticMemory:
        """Initialize semantic memory for a new agent.
        
        Args:
            agent_id: ID of the agent to initialize memory for
            other_agent_ids: List of other agent IDs in the session
            
        Returns:
            New SemanticMemory object with default values
        """
        # Initialize trustworthiness with neutral values (0.5) for all agents
        trustworthiness = {other_id: 0.5 for other_id in other_agent_ids}
        
        # Initialize role suspicions with empty details
        role_suspicions = {
            other_id: {
                'is_suspicious': False,
                'confidence': 0.0,
                'evidence': []
            }
            for other_id in other_agent_ids
        }
        
        # Create semantic memory with default values
        semantic = SemanticMemory(
            agent_id=agent_id,
            core_beliefs={
                'trustworthiness': trustworthiness,
                'role_suspicions': role_suspicions
            },
            personality_drift={},
            strategic_insights=[],
            last_updated=0
        )
        
        # Save to storage
        self.save_semantic_memory(semantic)
        
        return semantic

    def update_beliefs(
        self,
        agent_id: str,
        new_beliefs: Dict[str, Any]
    ) -> SemanticMemory:
        """Update core beliefs for an agent.
        
        Args:
            agent_id: ID of the agent to update beliefs for
            new_beliefs: Dictionary of new belief updates
            
        Returns:
            Updated SemanticMemory object
        """
        # Load existing semantic memory
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            # Initialize if doesn't exist
            semantic = SemanticMemory(
                agent_id=agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
        
        # Update core beliefs
        for key, value in new_beliefs.items():
            if key in semantic.core_beliefs and isinstance(semantic.core_beliefs[key], dict):
                # Merge dictionaries for nested structures
                semantic.core_beliefs[key].update(value)
            else:
                # Replace for simple values or new keys
                semantic.core_beliefs[key] = value
        
        # Validate and save
        semantic = SemanticMemory(**semantic.model_dump())
        self.save_semantic_memory(semantic)
        
        return semantic

    def record_personality_drift(
        self,
        agent_id: str,
        axis: str,
        value: float,
        trigger: str,
        day: int
    ) -> SemanticMemory:
        """Record a personality drift entry for an agent.
        
        Args:
            agent_id: ID of the agent
            axis: Personality axis (e.g., 'openness', 'neuroticism')
            value: New value for the axis
            trigger: What caused the drift
            day: Day number when drift occurred
            
        Returns:
            Updated SemanticMemory object
        """
        # Load existing semantic memory
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            # Initialize if doesn't exist
            semantic = SemanticMemory(
                agent_id=agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=day
            )
        
        # Add drift entry
        semantic.add_drift_entry(axis, value, trigger, day)
        
        # Update last_updated day
        semantic.update_day(day)
        
        # Save
        self.save_semantic_memory(semantic)
        
        return semantic

    def add_strategic_insight(
        self,
        agent_id: str,
        insight: str
    ) -> SemanticMemory:
        """Add a strategic insight for an agent.
        
        Args:
            agent_id: ID of the agent
            insight: Insight string to add
            
        Returns:
            Updated SemanticMemory object
        """
        # Load existing semantic memory
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            # Initialize if doesn't exist
            semantic = SemanticMemory(
                agent_id=agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
        
        # Add insight
        semantic.add_strategic_insight(insight)
        
        # Save
        self.save_semantic_memory(semantic)
        
        return semantic

    def get_belief_about(
        self,
        agent_id: str,
        target_id: str
    ) -> Optional[Dict[str, Any]]:
        """Get belief details about a specific agent.
        
        Args:
            agent_id: ID of the agent whose belief to retrieve
            target_id: ID of the target agent
            
        Returns:
            Dictionary containing trustworthiness and role suspicion,
            or None if not found
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return None
        
        trustworthiness = semantic.get_trustworthiness(target_id)
        role_suspicion = semantic.get_role_suspicion(target_id)
        
        return {
            'trustworthiness': trustworthiness,
            'role_suspicion': role_suspicion
        }

    def get_personality_drift(
        self,
        agent_id: str,
        axis: str
    ) -> List[Dict[str, Any]]:
        """Get personality drift history for a specific axis.
        
        Args:
            agent_id: ID of the agent
            axis: Personality axis
            
        Returns:
            List of drift entries for the axis
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return []
        
        return semantic.personality_drift.get(axis, [])

    def get_latest_personality_value(
        self,
        agent_id: str,
        axis: str
    ) -> Optional[float]:
        """Get the latest personality value for an axis.
        
        Args:
            agent_id: ID of the agent
            axis: Personality axis
            
        Returns:
            Latest value or None if no drift entries exist
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return None
        
        return semantic.get_latest_drift_value(axis)

    def get_strategic_insights(
        self,
        agent_id: str
    ) -> List[str]:
        """Get all strategic insights for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            List of strategic insights
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return []
        
        return semantic.strategic_insights

    def update_trustworthiness(
        self,
        agent_id: str,
        target_id: str,
        trust_level: float
    ) -> SemanticMemory:
        """Update trustworthiness level for a specific agent.
        
        Args:
            agent_id: ID of the agent whose belief to update
            target_id: ID of the target agent
            trust_level: New trust level (0.0 to 1.0)
            
        Returns:
            Updated SemanticMemory object
        """
        # Load existing semantic memory
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            # Initialize if doesn't exist
            semantic = SemanticMemory(
                agent_id=agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
        
        # Set trustworthiness
        semantic.set_trustworthiness(target_id, trust_level)
        
        # Save
        self.save_semantic_memory(semantic)
        
        return semantic

    def update_role_suspicion(
        self,
        agent_id: str,
        target_id: str,
        suspicion: Dict[str, Any]
    ) -> SemanticMemory:
        """Update role suspicion details for a specific agent.
        
        Args:
            agent_id: ID of the agent whose belief to update
            target_id: ID of the target agent
            suspicion: Suspicion details dict
            
        Returns:
            Updated SemanticMemory object
        """
        # Load existing semantic memory
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            # Initialize if doesn't exist
            semantic = SemanticMemory(
                agent_id=agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
        
        # Set role suspicion
        semantic.set_role_suspicion(target_id, suspicion)
        
        # Save
        self.save_semantic_memory(semantic)
        
        return semantic

    def get_all_trustworthiness(
        self,
        agent_id: str
    ) -> Dict[str, float]:
        """Get all trustworthiness levels for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            Dictionary mapping agent_id to trust level
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return {}
        
        return semantic.core_beliefs.get('trustworthiness', {})

    def get_all_role_suspicions(
        self,
        agent_id: str
    ) -> Dict[str, Dict[str, Any]]:
        """Get all role suspicions for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            Dictionary mapping agent_id to suspicion details
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return {}
        
        return semantic.core_beliefs.get('role_suspicions', {})

    def delete_semantic_memory(self, agent_id: str) -> bool:
        """Delete semantic memory for an agent.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            True if deleted, False if not found
        """
        return self.store.delete_semantic_memory(agent_id)

    def list_agents_with_semantic_memory(self) -> List[str]:
        """List all agents that have semantic memory.
        
        Returns:
            List of agent IDs
        """
        return self.store.list_semantic_memories()

    def get_memory_summary(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Get a summary of an agent's semantic memory.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            Dictionary with summary statistics or None if not found
        """
        semantic = self.load_semantic_memory(agent_id)
        
        if semantic is None:
            return None
        
        return {
            'agent_id': semantic.agent_id,
            'last_updated': semantic.last_updated,
            'trust_count': len(semantic.core_beliefs.get('trustworthiness', {})),
            'suspicion_count': len(semantic.core_beliefs.get('role_suspicions', {})),
            'drift_axes': list(semantic.personality_drift.keys()),
            'insights_count': len(semantic.strategic_insights)
        }
