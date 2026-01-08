"""Conversation models."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum


class ConversationType(str, Enum):
    """Types of conversations."""
    USER_AGENT = "user_agent"
    AGENT_AGENT = "agent_agent"
    ROUND_TABLE = "round_table"
    TOWER = "tower"
    BREAKFAST = "breakfast"


class Message(BaseModel):
    """A single message in a conversation."""
    speaker: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    conversation_id: str = ""


class Conversation(BaseModel):
    """A conversation between agents."""
    conversation_id: str
    conversation_type: ConversationType
    participants: List[str]
    messages: List[Dict[str, Any]] = []
    created_at: datetime = Field(default_factory=datetime.now)
    status: str = "active"  # active, paused, completed
