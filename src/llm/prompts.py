"""Prompt templates and generation."""

from typing import Dict, Any, List
from src.models.agent import Persona
from src.models.memory import SemanticMemory, EpisodicMemory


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


def format_stm_for_extraction(stm: List[Dict[str, Any]]) -> str:
    """Format STM for event extraction prompt.

    Args:
        stm: Short-term memory list

    Returns:
        Formatted STM string
    """
    if not stm:
        return "No memories today."

    formatted = ""
    for i, msg in enumerate(stm, 1):
        speaker = msg.get('speaker', 'Unknown')
        content = msg.get('content', '')
        timestamp = msg.get('timestamp', '')
        formatted += f"{i}. [{timestamp}] {speaker}: {content}\n"

    return formatted


def build_extract_events_prompt(stm: List[Dict[str, Any]], persona: Persona) -> str:
    """Build prompt for extracting salient events from STM.

    Args:
        stm: Short-term memory list
        persona: Agent's persona

    Returns:
        System prompt for extracting salient events
    """
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}. {persona.demographics.background}

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}

YOUR SHORT-TERM MEMORY (today's events):
{format_stm_for_extraction(stm)}

TASK: Extract the most important events from today that are worth remembering.

CONSIDER:
- What events are meaningful to you based on your personality?
- Which interactions revealed something important?
- What accusations or discoveries happened?
- Who did you talk to and what was significant?
- Filter out trivial exchanges and small talk

OUTPUT FORMAT (JSON):
{{
  "events": [
    {{
      "type": "conversation|observation|accusation|discovery",
      "description": "Brief description of what happened",
      "participants": ["agent_id1", "agent_id2"],
      "importance": 0.8
    }}
  ]
}}

Return ONLY valid JSON, no other text."""
    return prompt


def build_summarize_event_prompt(event: Dict[str, Any], persona: Persona) -> str:
    """Build prompt for summarizing an event through personality lens.

    Args:
        event: Event dictionary
        persona: Agent's persona

    Returns:
        System prompt for summarizing event
    """
    prompt = f"""You are {persona.name}.

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}
Tendencies: {', '.join(persona.communication_style.tendencies) if persona.communication_style.tendencies else 'None specified'}

EVENT TO SUMMARIZE:
Type: {event['type']}
Description: {event['description']}
Participants: {', '.join(event['participants'])}

TASK: Summarize this event from YOUR perspective.

INSTRUCTIONS:
- Write as if you're remembering this event
- Use your natural communication style
- Include how it made you feel (emotional tone from -1.0 to 1.0)
- Note any changes in your suspicions about specific agents
- Be concise but capture key details
- 1-2 sentences maximum

OUTPUT FORMAT (JSON):
{{
  "summary": "Your personal summary of the event",
  "emotional_valence": 0.5,
  "suspicion_delta": {{
    "agent_id": 0.1
  }}
}}

Return ONLY valid JSON, no other text."""
    return prompt


def format_semantic_memory_for_prompt(semantic: SemanticMemory) -> str:
    """Format semantic memory for Reflect-Evolve prompt.

    Args:
        semantic: SemanticMemory object

    Returns:
        Formatted semantic memory string
    """
    formatted = "CURRENT BELIEFS:\n"
    
    # Trustworthiness
    trust = semantic.core_beliefs.get('trustworthiness', {})
    if trust:
        formatted += "Trustworthiness levels:\n"
        for agent_id, level in trust.items():
            formatted += f"  - {agent_id}: {level:.2f}\n"
    
    # Role suspicions
    suspicions = semantic.core_beliefs.get('role_suspicions', {})
    if suspicions:
        formatted += "\nRole suspicions:\n"
        for agent_id, suspicion in suspicions.items():
            formatted += f"  - {agent_id}: {suspicion}\n"
    
    # Strategic insights
    if semantic.strategic_insights:
        formatted += f"\nStrategic insights ({len(semantic.strategic_insights)}):\n"
        for insight in semantic.strategic_insights:
            formatted += f"  - {insight}\n"
    
    # Personality drift
    if semantic.personality_drift:
        formatted += "\nPersonality drift history:\n"
        for axis, drift_list in semantic.personality_drift.items():
            formatted += f"  - {axis}: {len(drift_list)} changes\n"
    
    return formatted


def format_episodes_for_prompt(episodes: List[EpisodicMemory]) -> str:
    """Format episodic memories for Reflect-Evolve prompt.

    Args:
        episodes: List of EpisodicMemory objects

    Returns:
        Formatted episodes string
    """
    if not episodes:
        return "No recent episodic memories."
    
    formatted = "RECENT EPISODIC MEMORIES:\n"
    for episode in episodes:
        formatted += f"\nDay {episode.day_number} - {episode.memory_type}:\n"
        formatted += f"  Summary: {episode.summary}\n"
        if episode.participants:
            formatted += f"  Participants: {', '.join(episode.participants)}\n"
        if episode.emotional_valence is not None:
            formatted += f"  Emotional valence: {episode.emotional_valence:.2f}\n"
    
    return formatted


def build_reflect_evolve_prompt(
    semantic: SemanticMemory,
    recent_episodes: List[EpisodicMemory],
    persona: Persona
) -> str:
    """Build prompt for Reflect-Evolve semantic memory update.

    Args:
        semantic: Current semantic memory
        recent_episodes: Recent episodic memories
        persona: Agent's persona

    Returns:
        System prompt for Reflect-Evolve
    """
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}. {persona.demographics.background}

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}

{format_semantic_memory_for_prompt(semantic)}

{format_episodes_for_prompt(recent_episodes)}

TASK: Reflect on your recent experiences and evolve your beliefs.

INSTRUCTIONS:
- Review your recent memories carefully
- Identify patterns and insights from your experiences
- Update your trust in others based on evidence and interactions
- Note any subtle personality changes (max change of 0.2 per axis)
- Extract strategic insights about the game and other players
- Be thoughtful, introspective, and honest with yourself
- Consider your personality traits - how would YOU process this?

OUTPUT FORMAT (JSON):
{{
  "updated_beliefs": {{
    "trustworthiness": {{
      "agent_id": 0.7
    }},
    "role_suspicions": {{
      "agent_id": {{
        "is_suspicious": true,
        "confidence": 0.8,
        "evidence": ["evidence1", "evidence2"]
      }}
    }}
  }},
  "personality_drift": [
    {{
      "axis": "neuroticism",
      "value": 0.6,
      "trigger": "description of what caused the change"
    }}
  ],
  "strategic_insights": [
    "new strategic insight 1",
    "new strategic insight 2"
  ]
}}

Return ONLY valid JSON, no other text."""
    return prompt
