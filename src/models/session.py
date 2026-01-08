"""Session models."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime


class GameState(BaseModel):
    """Current game state."""
    day: int = 1
    phase: str = "setup"  # setup, breakout, round_table, tower, breakfast, vote
    alive_agents: List[str] = []
    murdered_this_night: Optional[str] = None
    banished_yesterday: Optional[Dict[str, Any]] = None


class SessionConfig(BaseModel):
    """Session configuration."""
    num_players: int = Field(ge=4, le=12, default=8)
    traitor_count: int = Field(ge=1, le=4, default=2)
    model_budget: str = "cheap"
    memory_strategy: str = "recency_weighted"


class Session(BaseModel):
    """A game session."""
    session_id: str
    config: SessionConfig
    agents: List[str] = []  # Agent IDs
    game_state: GameState
    created_at: datetime = Field(default_factory=datetime.now)
