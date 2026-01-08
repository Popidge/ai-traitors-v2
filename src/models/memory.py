"""Memory models."""

from pydantic import BaseModel
from typing import List, Dict, Any
from datetime import datetime


class ShortTermMemory(BaseModel):
    """Short-term memory for an agent (current day only)."""
    agent_id: str
    day: int
    messages: List[Dict[str, Any]] = []
    current_context: Dict[str, Any] = {}
