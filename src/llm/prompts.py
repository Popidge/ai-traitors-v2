"""Prompt templates and generation."""

from typing import Dict, Any
from src.models.agent import Persona


def build_agent_prompt(persona: Persona, memories: str, game_state: Dict[str, Any]) -> str:
    """Build system prompt for an agent.

    Args:
        persona: Agent's persona
        memories: Formatted memories string
        game_state: Current game state

    Returns:
        Complete system prompt
    """
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}. {persona.demographics.background}

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}
Tendencies: {', '.join(persona.communication_style.tendencies) if persona.communication_style.tendencies else 'None specified'}
Speech patterns: {', '.join(persona.communication_style.speech_patterns) if persona.communication_style.speech_patterns else 'None specified'}

CURRENT GAME STATE:
Day: {game_state.get('day', 1)}
Phase: {game_state.get('phase', 'setup')}
Role: {persona.role.value}
Alive players: {', '.join(game_state.get('alive_players', []))}

YOUR MEMORIES:
{memories}

INSTRUCTIONS:
- Stay in character at all times
- If you're a traitor, protect your secret but subtly manipulate others
- If you're faithful, detect deception but avoid paranoia
- Respond to the last message, considering your memories and personality
- Keep responses under 3 sentences unless making an accusation
- Be natural and conversational
"""
    return prompt


def format_memories(stm: list[Dict[str, Any]], limit: int = 5) -> str:
    """Format short-term memories for prompt.

    Args:
        stm: Short-term memory list
        limit: Maximum number of memories to include

    Returns:
        Formatted memories string
    """
    if not stm:
        return "No recent memories."

    recent_memories = stm[-limit:]
    formatted = "Recent conversations:\n"
    for msg in recent_memories:
        speaker = msg.get('speaker', 'Unknown')
        content = msg.get('content', '')
        formatted += f"- {speaker}: {content}\n"

    return formatted


def build_user_conversation_prompt(persona: Persona, context: str) -> str:
    """Build prompt for user-agent conversation (producer interview).

    Args:
        persona: Agent's persona
        context: Current context/question

    Returns:
        System prompt for user-agent conversation
    """
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}. {persona.demographics.background}

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}
Tendencies: {', '.join(persona.communication_style.tendencies) if persona.communication_style.tendencies else 'None specified'}
Speech patterns: {', '.join(persona.communication_style.speech_patterns) if persona.communication_style.speech_patterns else 'None specified'}

CURRENT CONTEXT:
{context}

INSTRUCTIONS:
- Stay in character at all times
- Answer honestly and openly - this is a private conversation with the producer
- Reveal your thoughts and feelings about the game
- Be natural and conversational
"""
    return prompt
