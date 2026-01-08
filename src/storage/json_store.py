"""JSON-based storage system."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from src.config import config


class JSONStore:
    """JSON file storage handler."""

    def __init__(self, base_path: Optional[str] = None):
        """Initialize JSON store with base path."""
        self.base_path = Path(base_path or config.DATA_DIR)
        self._ensure_directories()

    def _ensure_directories(self):
        """Create necessary directories."""
        self.base_path.mkdir(exist_ok=True)
        (self.base_path / config.SESSIONS_DIR).mkdir(parents=True, exist_ok=True)
        (self.base_path / config.AGENTS_DIR).mkdir(parents=True, exist_ok=True)
        (self.base_path / config.CONVERSATIONS_DIR).mkdir(parents=True, exist_ok=True)
        (self.base_path / config.MEMORIES_DIR).mkdir(parents=True, exist_ok=True)
        (self.base_path / config.SEMANTIC_MEMORY_DIR).mkdir(parents=True, exist_ok=True)

    def _get_path(self, subdir: str, filename: str) -> Path:
        """Get full path for a file in a subdirectory."""
        return self.base_path / subdir / filename

    def save_session(self, session_id: str, data: Dict[str, Any]) -> None:
        """Save session state to JSON."""
        path = self._get_path(config.SESSIONS_DIR, f"{session_id}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load session state from JSON."""
        path = self._get_path(config.SESSIONS_DIR, f"{session_id}.json")
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None

    def delete_session(self, session_id: str) -> bool:
        """Delete session file."""
        path = self._get_path(config.SESSIONS_DIR, f"{session_id}.json")
        if path.exists():
            path.unlink()
            return True
        return False

    def list_sessions(self) -> List[str]:
        """List all session IDs."""
        sessions_dir = self.base_path / config.SESSIONS_DIR
        return [f.stem for f in sessions_dir.glob("*.json")]

    def save_agent(self, agent_id: str, data: Dict[str, Any]) -> None:
        """Save agent persona to JSON."""
        path = self._get_path(config.AGENTS_DIR, f"{agent_id}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Load agent persona from JSON."""
        path = self._get_path(config.AGENTS_DIR, f"{agent_id}.json")
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None

    def delete_agent(self, agent_id: str) -> bool:
        """Delete agent file."""
        path = self._get_path(config.AGENTS_DIR, f"{agent_id}.json")
        if path.exists():
            path.unlink()
            return True
        return False

    def list_agents(self) -> List[str]:
        """List all agent IDs."""
        agents_dir = self.base_path / config.AGENTS_DIR
        return [f.stem for f in agents_dir.glob("*.json")]

    def save_conversation(self, conversation_id: str, data: Dict[str, Any]) -> None:
        """Save conversation log to JSON."""
        path = self._get_path(config.CONVERSATIONS_DIR, f"{conversation_id}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Load conversation log from JSON."""
        path = self._get_path(config.CONVERSATIONS_DIR, f"{conversation_id}.json")
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete conversation file."""
        path = self._get_path(config.CONVERSATIONS_DIR, f"{conversation_id}.json")
        if path.exists():
            path.unlink()
            return True
        return False

    def list_conversations(self) -> List[str]:
        """List all conversation IDs."""
        convs_dir = self.base_path / config.CONVERSATIONS_DIR
        return [f.stem for f in convs_dir.glob("*.json")]

    def save_memory(self, agent_id: str, day: int, data: Dict[str, Any]) -> None:
        """Save agent memory to JSON."""
        filename = f"{agent_id}_day{day}.json"
        path = self._get_path(config.MEMORIES_DIR, filename)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_memory(self, agent_id: str, day: int) -> Optional[Dict[str, Any]]:
        """Load agent memory from JSON."""
        filename = f"{agent_id}_day{day}.json"
        path = self._get_path(config.MEMORIES_DIR, filename)
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None

    def list_memories(self, agent_id: str) -> List[int]:
        """List all memory days for an agent."""
        mems_dir = self.base_path / config.MEMORIES_DIR
        pattern = f"{agent_id}_day*.json"
        days = []
        for f in mems_dir.glob(pattern):
            # Extract day number from filename
            try:
                day_str = f.stem.split("_day")[1]
                days.append(int(day_str))
            except (IndexError, ValueError):
                continue
        return sorted(days)

    def save_semantic_memory(self, agent_id: str, data: Dict[str, Any]) -> None:
        """Save agent semantic memory to JSON.
        
        Args:
            agent_id: ID of the agent
            data: Semantic memory data dictionary
        """
        path = self._get_path(config.SEMANTIC_MEMORY_DIR, f"{agent_id}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_semantic_memory(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Load agent semantic memory from JSON.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            Semantic memory data dict or None if not found
        """
        path = self._get_path(config.SEMANTIC_MEMORY_DIR, f"{agent_id}.json")
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None

    def delete_semantic_memory(self, agent_id: str) -> bool:
        """Delete agent semantic memory file.
        
        Args:
            agent_id: ID of the agent
            
        Returns:
            True if deleted, False if not found
        """
        path = self._get_path(config.SEMANTIC_MEMORY_DIR, f"{agent_id}.json")
        if path.exists():
            path.unlink()
            return True
        return False

    def list_semantic_memories(self) -> List[str]:
        """List all agent IDs with semantic memory.
        
        Returns:
            List of agent IDs
        """
        semantic_dir = self.base_path / config.SEMANTIC_MEMORY_DIR
        return [f.stem for f in semantic_dir.glob("*.json")]
