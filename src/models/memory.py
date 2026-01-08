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
    suspicion_delta: Optional[float] = Field(
        default=None,
        description="Change in suspicion levels from this memory"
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
