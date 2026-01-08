# Task 4: Sleep Consolidation System - Implementation Plan

## Overview

Implement the Sleep Consolidation System that processes agents' short-term memory (STM) at the end of each day, consolidates it into episodic memory with embeddings, and periodically updates semantic memory through a "Reflect-Evolve" process.

## Architecture

```mermaid
graph TB
    subgraph "Sleep Consolidation Pipeline"
        STM[Short-Term Memory<br/>JSON]
        Extract[Extract Salient Events<br/>LLM]
        Summarize[Summarize Events<br/>Personality-Aware]
        Embed[Generate Embeddings<br/>OpenRouter]
        EM[Episodic Memory<br/>SQLite + Vectors]
        Reflect[Reflect-Evolve<br/>Every 2 Days]
        SM[Semantic Memory<br/>JSON]
        Clear[Clear STM]
    end
    
    STM --> Extract
    Extract --> Summarize
    Summarize --> Embed
    Embed --> EM
    EM --> Reflect
    Reflect --> SM
    EM --> Clear
    
    style Extract fill:#e1f5ff
    style Summarize fill:#e1f5ff
    style Embed fill:#e1f5ff
    style Reflect fill:#fff4e1
```

## Implementation Components

### 1. SleepConsolidationManager Class

**File**: `src/agents/sleep_consolidation_manager.py`

**Responsibilities**:
- Coordinate the entire sleep consolidation pipeline
- Extract salient events from STM
- Generate personality-aware summaries
- Create and store episodic memories with embeddings
- Run Reflect-Evolve on even days
- Clear STM after consolidation

**Dependencies**:
- `MemoryManager` - For STM operations
- `EpisodicMemoryManager` - For episodic memory storage
- `SemanticMemoryManager` - For semantic memory updates
- `EmbeddingClient` - For generating embeddings
- `OpenRouterClient` - For LLM calls

### 2. Prompt Templates

**File**: `src/llm/prompts.py` (extend)

**New Prompt Functions**:
1. `build_extract_events_prompt()` - Extract salient events from STM
2. `build_summarize_event_prompt()` - Personality-aware event summarization
3. `build_reflect_evolve_prompt()` - Reflect-Evolve for semantic memory updates

### 3. Detailed Method Specifications

#### 3.1 `extract_salient_events(stm, persona)`

**Purpose**: Extract important events from STM that are worth remembering

**Input**:
- `stm`: List of STM messages
- `persona`: Agent's Persona object

**Output**: List of salient event dictionaries with:
- `event_id`: Unique identifier
- `type`: Event type (conversation, observation, etc.)
- `description`: Brief description of the event
- `participants`: List of involved agent IDs
- `importance`: Score (0.0 to 1.0)

**LLM Prompt Strategy**:
- Ask LLM to identify events worth remembering
- Filter out trivial exchanges
- Focus on meaningful interactions, accusations, discoveries
- Consider agent's personality (what they find important)

#### 3.2 `summarize_event(event, persona)`

**Purpose**: Create a personality-aware summary of an event

**Input**:
- `event`: Event dictionary from extract_salient_events
- `persona`: Agent's Persona object

**Output**: Summary string that:
- Captures key information
- Reflects agent's perspective and biases
- Uses agent's communication style
- Includes emotional tone

**LLM Prompt Strategy**:
- Provide event details
- Include agent's personality traits
- Ask for summary through their lens
- Capture emotional valence (-1.0 to 1.0)
- Note any suspicion changes

#### 3.3 `reflect_evolve(agent, recent_episodes)`

**Purpose**: Update semantic memory based on recent experiences

**Input**:
- `agent`: Agent object with persona and semantic memory
- `recent_episodes`: List of recent EpisodicMemory objects (last 3 days)

**Output**: Updated SemanticMemory object with:
- Updated trustworthiness values
- Updated role suspicions
- New personality drift entries
- New strategic insights
- Updated last_updated day

**LLM Prompt Strategy**:
- Provide current semantic memory
- Provide recent episodic memories
- Ask to synthesize and evolve beliefs
- Consider personality traits
- Identify patterns and insights
- Update trust levels based on evidence

**Execution Schedule**: Every 2 days (day % 2 == 0)

#### 3.4 `consolidate_sleep(agent, day)`

**Purpose**: Execute full sleep consolidation pipeline

**Input**:
- `agent`: Agent object with persona and STM
- `day`: Current day number

**Output**: Consolidation result dictionary with:
- `agent_id`: Agent ID
- `day`: Day number
- `events_extracted`: Number of salient events extracted
- `memories_created`: Number of episodic memories created
- `semantic_updated`: Whether semantic memory was updated
- `stm_cleared`: Whether STM was cleared

**Pipeline Steps**:
1. Get STM from agent
2. Extract salient events using LLM
3. For each event:
   - Generate personality-aware summary
   - Create embedding
   - Store in episodic memory
4. If day % 2 == 0:
   - Retrieve recent episodic memories (last 3 days)
   - Run Reflect-Evolve
   - Update semantic memory
5. Clear STM
6. Return consolidation result

### 4. Prompt Templates Design

#### 4.1 Extract Salient Events Prompt

```python
def build_extract_events_prompt(stm: List[Dict], persona: Persona) -> str:
    """Build prompt for extracting salient events from STM."""
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}.

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

YOUR SHORT-TERM MEMORY (today's events):
{format_stm_for_extraction(stm)}

TASK: Extract the most important events from today that are worth remembering.

CONSIDER:
- What events are meaningful to you based on your personality?
- Which interactions revealed something important?
- What accusations or discoveries happened?
- Who did you talk to and what was significant?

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
```

#### 4.2 Summarize Event Prompt

```python
def build_summarize_event_prompt(event: Dict, persona: Persona) -> str:
    """Build prompt for summarizing an event through personality lens."""
    prompt = f"""You are {persona.name}.

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

Communication style: {persona.communication_style.tone}

EVENT TO SUMMARIZE:
Type: {event['type']}
Description: {event['description']}
Participants: {', '.join(event['participants'])}

TASK: Summarize this event from YOUR perspective.

INSTRUCTIONS:
- Write as if you're remembering this event
- Use your natural communication style
- Include how it made you feel (emotional tone)
- Note any changes in your suspicions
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
```

#### 4.3 Reflect-Evolve Prompt

```python
def build_reflect_evolve_prompt(
    semantic: SemanticMemory,
    recent_episodes: List[EpisodicMemory],
    persona: Persona
) -> str:
    """Build prompt for Reflect-Evolve semantic memory update."""
    prompt = f"""You are {persona.name}.

Your personality traits:
- Openness: {persona.personality_traits.openness:.1f}
- Conscientiousness: {persona.personality_traits.conscientiousness:.1f}
- Extraversion: {persona.personality_traits.extraversion:.1f}
- Agreeableness: {persona.personality_traits.agreeableness:.1f}
- Neuroticism: {persona.personality_traits.neuroticism:.1f}

CURRENT SEMANTIC MEMORY:
{format_semantic_memory_for_prompt(semantic)}

RECENT EPISODIC MEMORIES (last 3 days):
{format_episodes_for_prompt(recent_episodes)}

TASK: Reflect on your recent experiences and evolve your beliefs.

INSTRUCTIONS:
- Review your recent memories
- Identify patterns and insights
- Update your trust in others based on evidence
- Note any personality changes
- Extract strategic insights
- Be thoughtful and introspective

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
```

### 5. Error Handling

**Scenarios to Handle**:
1. Empty STM - Skip consolidation, log warning
2. LLM API failure - Retry with exponential backoff, fallback to simple summary
3. Embedding generation failure - Retry, fallback to None
4. Database write failure - Log error, continue with next agent
5. Semantic memory not found - Initialize new semantic memory
6. Invalid LLM response - Parse error, retry with simpler prompt

### 6. Testing Strategy

#### 6.1 Unit Tests

**File**: `tests/test_sleep_consolidation_manager.py`

**Test Cases**:
1. `test_extract_salient_events()` - Mock LLM, verify event extraction
2. `test_summarize_event()` - Mock LLM, verify personality-aware summary
3. `test_reflect_evolve()` - Mock LLM, verify semantic memory updates
4. `test_consolidate_sleep()` - Full pipeline with mocked dependencies
5. `test_consolidate_sleep_empty_stm()` - Handle empty STM gracefully
6. `test_consolidate_sleep_llm_failure()` - Handle LLM failures
7. `test_consolidate_sleep_embedding_failure()` - Handle embedding failures
8. `test_consolidate_sleep_even_day()` - Verify Reflect-Evolve runs
9. `test_consolidate_sleep_odd_day()` - Verify Reflect-Evolve doesn't run

#### 6.2 Integration Tests

**File**: `tests/test_sleep_consolidation_integration.py`

**Test Cases**:
1. `test_full_consolidation_pipeline()` - End-to-end with real components
2. `test_consolidation_multiple_agents()` - Consolidate multiple agents
3. `test_consolidation_over_multiple_days()` - Verify semantic memory evolution
4. `test_consolidation_with_real_llm()` - Integration test with actual LLM (optional)

### 7. Implementation Order

1. **Step 1**: Create prompt template functions in `src/llm/prompts.py`
2. **Step 2**: Create `SleepConsolidationManager` class skeleton
3. **Step 3**: Implement `extract_salient_events()` method
4. **Step 4**: Implement `summarize_event()` method
5. **Step 5**: Implement `reflect_evolve()` method
6. **Step 6**: Implement `consolidate_sleep()` method
7. **Step 7**: Add error handling and logging
8. **Step 8**: Create unit tests
9. **Step 9**: Create integration tests
10. **Step 10**: Run tests and fix issues
11. **Step 11**: Document the implementation

### 8. Configuration

**Add to `src/config.py`**:
```python
# Sleep Consolidation
REFLECT_EVOLVE_INTERVAL: int = int(os.getenv("REFLECT_EVOLVE_INTERVAL", "2"))  # Days
CONSOLIDATION_MAX_RETRIES: int = int(os.getenv("CONSOLIDATION_MAX_RETRIES", "3"))
CONSOLIDATION_RETRY_DELAY: float = float(os.getenv("CONSOLIDATION_RETRY_DELAY", "1.0"))
```

### 9. Dependencies

**New Imports in `src/agents/sleep_consolidation_manager.py`**:
```python
from typing import List, Dict, Any, Optional
from src.models.agent import Agent
from src.models.memory import EpisodicMemory, SemanticMemory
from src.agents.memory_manager import MemoryManager
from src.agents.episodic_memory_manager import EpisodicMemoryManager
from src.agents.semantic_memory_manager import SemanticMemoryManager
from src.llm.embedding_client import EmbeddingClient
from src.llm.openrouter_client import OpenRouterClient
from src.llm.prompts import (
    build_extract_events_prompt,
    build_summarize_event_prompt,
    build_reflect_evolve_prompt
)
from src.config import config
import json
import asyncio
import logging
```

### 10. Logging

**Logging Strategy**:
- Use Python's `logging` module
- Log at INFO level for normal operations
- Log at WARNING level for recoverable errors
- Log at ERROR level for critical failures
- Include agent_id and day in all log messages

**Example Log Messages**:
```
INFO: Starting sleep consolidation for agent {agent_id} on day {day}
INFO: Extracted {count} salient events from STM
INFO: Created {count} episodic memories
INFO: Running Reflect-Evolve for agent {agent_id}
INFO: Updated semantic memory with {count} new insights
WARNING: LLM API call failed, retrying (attempt {attempt}/{max_retries})
ERROR: Failed to consolidate sleep for agent {agent_id}: {error}
```

### 11. Performance Considerations

1. **Batch Embedding**: If multiple events, use `embed_batch()` for efficiency
2. **Async Operations**: Use async/await for LLM and embedding calls
3. **Rate Limiting**: Implement rate limiting for LLM API calls
4. **Caching**: Consider caching LLM responses for similar prompts
5. **Parallel Processing**: Consolidate multiple agents concurrently (future enhancement)

### 12. Success Criteria

- ✅ Agents can consolidate STM to episodic memory with embeddings
- ✅ Salient events are extracted accurately from STM
- ✅ Summaries reflect agent's personality and perspective
- ✅ Semantic memory updates every 2 days with personality evolution
- ✅ STM is cleared after successful consolidation
- ✅ Errors are handled gracefully without crashing
- ✅ All tests pass (unit and integration)
- ✅ Consolidation completes in reasonable time (< 2 minutes for 8 agents)

### 13. Open Questions

1. **Event Importance Threshold**: What minimum importance score should trigger memory creation? (Suggested: 0.5)
2. **STM Retention**: Should any STM be retained after consolidation? (Suggested: No, clear all)
3. **Reflect-Evolve Scope**: Should it consider all episodes or just recent ones? (Suggested: Last 3 days)
4. **Personality Drift Limits**: How much can beliefs change in one Reflect-Evolve? (Suggested: Max 0.2 change per axis)
5. **Failure Recovery**: If consolidation fails, should STM be preserved? (Suggested: Yes, preserve for retry)

### 14. Future Enhancements

1. **Memory Decay**: Implement episodic memory decay over time
2. **Selective Consolidation**: Only consolidate events above importance threshold
3. **Dream Simulation**: Add dream-like processing during sleep
4. **Memory Reconsolidation**: Update old memories based on new information
5. **Emotional Memory**: Track emotional intensity and decay
6. **Cross-Agent Memory Sharing**: Allow some memory sharing between agents

## Next Steps

1. Review and approve this implementation plan
2. Begin implementation following the order specified in Section 7
3. Write tests alongside implementation
4. Run tests after each component is complete
5. Integrate with existing codebase
6. Document any deviations from the plan
