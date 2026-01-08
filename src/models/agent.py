"""Agent and Persona models."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any
from enum import Enum
from datetime import datetime


class Role(str, Enum):
    """Agent role in the game."""
    TRAITOR = "traitor"
    FAITHFUL = "faithful"
    UNKNOWN = "unknown"


class Demographics(BaseModel):
    """Demographic information for an agent."""
    age: int = Field(ge=18, le=100)
    occupation: str
    background: str = ""


class PersonalityTraits(BaseModel):
    """Big Five personality traits (0.0 to 1.0)."""
    openness: float = Field(ge=0.0, le=1.0, default=0.5)
    conscientiousness: float = Field(ge=0.0, le=1.0, default=0.5)
    extraversion: float = Field(ge=0.0, le=1.0, default=0.5)
    agreeableness: float = Field(ge=0.0, le=1.0, default=0.5)
    neuroticism: float = Field(ge=0.0, le=1.0, default=0.5)


class CommunicationStyle(BaseModel):
    """Communication style and patterns."""
    tone: str = ""
    tendencies: List[str] = []
    speech_patterns: List[str] = []


class Persona(BaseModel):
    """Complete persona definition for an agent."""
    agent_id: str
    name: str
    demographics: Demographics
    personality_traits: PersonalityTraits
    communication_style: CommunicationStyle
    role: Role = Role.UNKNOWN


class Agent(BaseModel):
    """Agent with persona and state."""
    persona: Persona
    is_alive: bool = True
    stm: List[Dict[str, Any]] = []  # Short-term memory
