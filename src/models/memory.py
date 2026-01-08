"""Memory models."""

from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional
from datetime import datetime
import uuid


class ShortTermMemory(BaseModel):
    """Short-term memory for an agent (current day only)."""
    agent_id: str
    day: int
    messages: List[Dict[str, Any]] = []
    current_context: Dict[str, Any] = {}


class EpisodicMemory(BaseModel):
    """Episodic memory for an agent (long-term, with embeddings)."""
    memory_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    day_number: int
    memory_type: str = Field(
        ...,
        description="Type of memory: conversation, observation, murder, vote"
    )
    summary: str = Field(..., description="LLM-generated summary of the event")
    participants: List[str] = Field(
        default_factory=list,
        description="List of agent IDs involved in this memory"
    )
    emotional_valence: Optional[float] = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Emotional tone from -1.0 (negative) to 1.0 (positive)"
    )
    suspicion_delta: Optional[Dict[str, float]] = Field(
        default=None,
        description="Change in suspicion levels from this memory (agent_id -> delta)"
    )
    embedding: Optional[List[float]] = Field(
        default=None,
        description="Vector embedding for semantic search (512-dim)"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    @field_validator('memory_type')
    @classmethod
    def validate_memory_type(cls, v: str) -> str:
        """Validate memory type is one of the allowed values."""
        allowed_types = {'conversation', 'observation', 'murder', 'vote'}
        if v not in allowed_types:
            raise ValueError(f"memory_type must be one of {allowed_types}")
        return v
    
    @field_validator('embedding')
    @classmethod
    def validate_embedding_dimensions(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        """Validate embedding has correct dimensions if provided."""
        if v is not None and len(v) != 512:
            raise ValueError(f"Embedding must have 512 dimensions, got {len(v)}")
        return v


class SemanticMemory(BaseModel):
    """Semantic memory for an agent (persistent beliefs and knowledge)."""
    
    agent_id: str = Field(..., description="Unique identifier for agent")
    core_beliefs: Dict[str, Any] = Field(
        default_factory=dict,
        description="Core beliefs about other agents and game"
    )
    personality_drift: Dict[str, List[Dict[str, Any]]] = Field(
        default_factory=dict,
        description="Personality drift tracking over time"
    )
    strategic_insights: List[str] = Field(
        default_factory=list,
        description="Learned patterns and strategic insights"
    )
    last_updated: int = Field(
        default=0,
        description="Day number when semantic memory was last updated"
    )
    
    @field_validator('core_beliefs')
    @classmethod
    def validate_core_beliefs(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """Validate core beliefs structure."""
        # Ensure trustworthiness values are in valid range
        if 'trustworthiness' in v:
            for agent_id, trust_level in v['trustworthiness'].items():
                if not isinstance(trust_level, (int, float)):
                    raise ValueError(f"Trustworthiness for {agent_id} must be a number")
                if not 0.0 <= trust_level <= 1.0:
                    raise ValueError(
                        f"Trustworthiness for {agent_id} must be between 0.0 and 1.0, got {trust_level}"
                    )
        return v
    
    @field_validator('personality_drift')
    @classmethod
    def validate_personality_drift(cls, v: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
        """Validate personality drift structure."""
        for axis, drift_list in v.items():
            if not isinstance(drift_list, list):
                raise ValueError(f"Personality drift for axis '{axis}' must be a list")
            
            for i, drift_entry in enumerate(drift_list):
                if not isinstance(drift_entry, dict):
                    raise ValueError(f"Drift entry {i} for axis '{axis}' must be a dict")
                
                # Check required fields
                required_fields = {'day', 'value', 'trigger'}
                if not required_fields.issubset(drift_entry.keys()):
                    missing = required_fields - drift_entry.keys()
                    raise ValueError(
                        f"Drift entry {i} for axis '{axis}' missing required fields: {missing}"
                    )
                
                # Validate value is a number
                if not isinstance(drift_entry['value'], (int, float)):
                    raise ValueError(f"Drift value for axis '{axis}' entry {i} must be a number")
                
                # Validate day is an integer
                if not isinstance(drift_entry['day'], int):
                    raise ValueError(f"Drift day for axis '{axis}' entry {i} must be an integer")
                
                # Validate trigger is a string
                if not isinstance(drift_entry['trigger'], str):
                    raise ValueError(f"Drift trigger for axis '{axis}' entry {i} must be a string")
        
        return v
    
    @field_validator('last_updated')
    @classmethod
    def validate_last_updated(cls, v: int) -> int:
        """Validate last_updated is non-negative."""
        if v < 0:
            raise ValueError(f"last_updated must be non-negative, got {v}")
        return v
    
    def get_trustworthiness(self, target_id: str) -> Optional[float]:
        """Get trustworthiness level for a specific agent.
        
        Args:
            target_id: Agent ID to get trust level for
            
        Returns:
            Trust level (0.0 to 1.0) or None if not found
        """
        trust_dict = self.core_beliefs.get('trustworthiness', {})
        return trust_dict.get(target_id)
    
    def set_trustworthiness(self, target_id: str, trust_level: float) -> None:
        """Set trustworthiness level for a specific agent.
        
        Args:
            target_id: Agent ID to set trust level for
            trust_level: Trust level (0.0 to 1.0)
        """
        if not 0.0 <= trust_level <= 1.0:
            raise ValueError(f"Trust level must be between 0.0 and 1.0, got {trust_level}")
        
        if 'trustworthiness' not in self.core_beliefs:
            self.core_beliefs['trustworthiness'] = {}
        
        self.core_beliefs['trustworthiness'][target_id] = trust_level
    
    def get_role_suspicion(self, target_id: str) -> Optional[Dict[str, Any]]:
        """Get role suspicion details for a specific agent.
        
        Args:
            target_id: Agent ID to get suspicion details for
            
        Returns:
            Suspicion details dict or None if not found
        """
        suspicion_dict = self.core_beliefs.get('role_suspicions', {})
        return suspicion_dict.get(target_id)
    
    def set_role_suspicion(self, target_id: str, suspicion: Dict[str, Any]) -> None:
        """Set role suspicion details for a specific agent.
        
        Args:
            target_id: Agent ID to set suspicion for
            suspicion: Suspicion details dict
        """
        if 'role_suspicions' not in self.core_beliefs:
            self.core_beliefs['role_suspicions'] = {}
        
        self.core_beliefs['role_suspicions'][target_id] = suspicion
    
    def add_drift_entry(self, axis: str, value: float, trigger: str, day: int) -> None:
        """Add a personality drift entry.
        
        Args:
            axis: Personality axis (e.g., 'openness', 'neuroticism')
            value: New value for the axis
            trigger: What caused the drift
            day: Day number when drift occurred
        """
        if axis not in self.personality_drift:
            self.personality_drift[axis] = []
        
        self.personality_drift[axis].append({
            'day': day,
            'value': value,
            'trigger': trigger
        })
    
    def get_latest_drift_value(self, axis: str) -> Optional[float]:
        """Get the latest drift value for a personality axis.
        
        Args:
            axis: Personality axis
            
        Returns:
            Latest value or None if no drift entries exist
        """
        if axis not in self.personality_drift or not self.personality_drift[axis]:
            return None
        
        return self.personality_drift[axis][-1]['value']
    
    def add_strategic_insight(self, insight: str) -> None:
        """Add a strategic insight.
        
        Args:
            insight: Insight string to add
        """
        if insight not in self.strategic_insights:  # Avoid duplicates
            self.strategic_insights.append(insight)
    
    def get_insights_count(self) -> int:
        """Get the number of strategic insights.
        
        Returns:
            Count of insights
        """
        return len(self.strategic_insights)
    
    def update_day(self, day: int) -> None:
        """Update the last_updated day.
        
        Args:
            day: New day number
        """
        if day < 0:
            raise ValueError(f"Day must be non-negative, got {day}")
        self.last_updated = day
