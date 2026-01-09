"""Vote models."""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import uuid


class Vote(BaseModel):
    """A vote cast by an agent during the voting phase."""
    
    vote_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    day_number: int = Field(..., description="Game day when vote was cast")
    voter_id: str = Field(..., description="ID of the agent who voted")
    target_id: str = Field(..., description="ID of the agent voted for")
    reasoning: str = Field(default="", description="LLM-generated explanation for the vote")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the vote was cast")
    
    def model_dump(self, **kwargs):
        """Override model_dump to ensure datetime is serialized as ISO string."""
        data = super().model_dump(**kwargs)
        if 'timestamp' in data and isinstance(data['timestamp'], datetime):
            data['timestamp'] = data['timestamp'].isoformat()
        return data
