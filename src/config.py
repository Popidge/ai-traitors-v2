"""Configuration management for AI Traitors."""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""

    # OpenRouter API
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-small-creative")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # Memory
    STM_TOKEN_LIMIT: int = int(os.getenv("STM_TOKEN_LIMIT", "2000"))

    # Storage
    DATA_DIR: str = "data"
    SESSIONS_DIR: str = "sessions"
    AGENTS_DIR: str = "agents"
    CONVERSATIONS_DIR: str = "conversations"
    MEMORIES_DIR: str = "memories"
    SEMANTIC_MEMORY_DIR: str = "semantic_memory"

    # Templates
    TEMPLATES_DIR: str = "templates"

    @classmethod
    def validate(cls) -> Optional[str]:
        """Validate configuration. Returns error message if invalid, None otherwise."""
        if not cls.OPENROUTER_API_KEY:
            return "OPENROUTER_API_KEY is required. Set it in .env file."
        return None


config = Config()
