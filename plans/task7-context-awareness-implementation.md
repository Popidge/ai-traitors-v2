# Task 7: Context Awareness Implementation Plan

## Overview

Task 7 implements context-aware memory retrieval so agents can access all their accumulated memories (STM, episodic, semantic) while understanding their current location and who they're talking to. The system trusts the LLM to roleplay appropriately with this full information set.

## Current Status

### ✅ Completed Subtasks

**Task 7.1: Add Location Context to Prompts**
- Location: [`src/llm/prompts.py`](src/llm/prompts.py:8-108)
- Tests: [`tests/test_location_context.py`](tests/test_location_context.py:1-237)
- Status: ✅ COMPLETE
- Implementation: [`build_agent_prompt()`](src/llm/prompts.py:8-108) accepts `location` and `participants` parameters and includes location-specific instructions

**Task 7.3: Filter Dead Agents**
- Location: [`src/conversation/orchestrator.py`](src/conversation/orchestrator.py:153-156)
- Tests: [`tests/test_dead_agent_filtering.py`](tests/test_dead_agent_filtering.py:1-319)
- Status: ✅ COMPLETE
- Implementation: All conversation methods filter for `agent.is_alive == True`

### 🔄 In Progress Subtask

**Task 7.2: Implement Context-Aware Memory Retrieval**
- Location: [`src/agents/memory_manager.py`](src/agents/memory_manager.py:1-213)
- Status: ⏳ NEEDS IMPLEMENTATION
- This is the main work for this task

## Design Philosophy

### Core Principles

1. **Full Memory Access**: Agents have access to ALL their accumulated memories:
   - STM (short-term): Recent conversations from current day
   - Episodic (long-term): Past events with vector similarity search
   - Semantic (beliefs): Trust levels, suspicions, strategic insights

2. **Context Awareness**: The system provides context about:
   - Who the agent is (identity, role, personality)
   - Where they are (Tower, Breakfast, Private, Round Table)
   - Who they're talking to (participants in current conversation)

3. **Trust the LLM**: The system trusts the LLM to:
   - Reference appropriate memories based on their role and situation
   - Roleplay appropriately without over-constraining
   - Use full memory access to make informed decisions

### Memory Retrieval Strategy

```mermaid
graph LR
    A[Agent needs context] --> B[Query/Context]
    B --> C[Retrieve STM]
    B --> D[Retrieve Episodic]
    B --> E[Retrieve Semantic]
    C --> F[Format memories]
    D --> F
    E --> F
    F --> G[Build prompt with location & participants]
    G --> H[Send to LLM]
```

## Implementation Details

### 1. Context-Aware Memory Retrieval Method

**File**: [`src/agents/memory_manager.py`](src/agents/memory_manager.py:1-213)

**New Method**: `retrieve_contextual_memories()`

**Signature**:
```python
async def retrieve_contextual_memories(
    self,
    agent: Agent,
    query: str,
    location: Optional[str] = None,
    participants: Optional[List[str]] = None,
    day: Optional[int] = None,
    top_k: int = 5
) -> str
```

**Parameters**:
- `agent`: Agent object with persona and STM
- `query`: Query text for episodic memory retrieval (e.g., "who is suspicious", "what happened at breakfast")
- `location`: Current location (Tower, Breakfast, Private, Round Table)
- `participants`: List of participant IDs in current conversation
- `day`: Current day number (for filtering)
- `top_k`: Maximum episodic memories to retrieve

**Return**: Formatted string combining all memory tiers for prompt inclusion

**Logic Flow**:

```mermaid
sequenceDiagram
    participant Orchestrator
    participant MemoryManager
    participant STM
    participant EpisodicManager
    participant SemanticManager
    participant Agent

    Orchestrator->>MemoryManager: retrieve_contextual_memories(agent, query, location, participants)
    MemoryManager->>STM: Get recent messages (limit=5)
    STM-->>MemoryManager: Recent STM messages
    MemoryManager->>EpisodicManager: retrieve_relevant(agent_id, query, top_k)
    EpisodicManager-->>MemoryManager: Relevant episodic memories
    MemoryManager->>SemanticManager: load_semantic_memory(agent_id)
    SemanticManager-->>MemoryManager: Semantic memory (beliefs, insights)
    MemoryManager->>MemoryManager: Format and combine memories
    MemoryManager-->>Orchestrator: Formatted memory string
```

**Memory Tier Retrieval**:

1. **STM (Short-Term Memory)**
   - Get last 5 messages from agent's STM
   - Filter by conversation type if needed (already implemented in [`filter_memories_by_context()`](src/agents/memory_manager.py:171-213))
   - Format as: "Recent conversations:\n- speaker: message"

2. **Episodic Memory**
   - Use [`EpisodicMemoryManager.retrieve_relevant()`](src/agents/episodic_memory_manager.py:57-86) with query
   - Get top_k most relevant memories via vector search
   - Format as: "Relevant past memories:\n- Day X: summary (participants)"

3. **Semantic Memory**
   - Load using [`SemanticMemoryManager.load_semantic_memory()`](src/agents/semantic_memory_manager.py:20-38)
   - Extract trustworthiness, role suspicions, strategic insights
   - Format as: "Your beliefs:\n- Trust in agent_id: level\n- Suspicion of agent_id: details\n- Strategic insights: ..."

**Location-Specific Context**:

The formatted memory string will include location-aware guidance:

- **Tower**: "You are in the Tower with fellow traitors. You have full access to all your memories about all players, but remember only traitors are in this room."

- **Breakfast**: "You are at breakfast. {victim} was murdered last night. You have full access to all your memories about all players as you react to this news."

- **Private**: "You are in a private conversation with {participants}. You have full access to all your memories about all players, but only the people in this room can hear you."

- **Round Table**: "You are at the Round Table with all agents. You have full access to all your memories as you discuss with everyone."

**Implementation Approach**:

```python
async def retrieve_contextual_memories(
    self,
    agent: Agent,
    query: str,
    location: Optional[str] = None,
    participants: Optional[List[str]] = None,
    day: Optional[int] = None,
    top_k: int = 5
) -> str:
    """Retrieve and format contextual memories for an agent.

    Combines STM, episodic, and semantic memories with location and participant context.
    Agents have full access to all accumulated memories while being aware of their
    current location and conversation participants.

    Args:
        agent: Agent object with persona and STM
        query: Query text for episodic memory retrieval
        location: Current location (Tower, Breakfast, Private, Round Table)
        participants: List of participant IDs in current conversation
        day: Current day number (for filtering)
        top_k: Maximum episodic memories to retrieve

    Returns:
        Formatted memory string for prompt inclusion
    """
    from src.agents.episodic_memory_manager import EpisodicMemoryManager
    from src.agents.semantic_memory_manager import SemanticMemoryManager

    memory_parts = []

    # 1. Retrieve STM (recent messages)
    stm_memories = self.get_recent_messages(agent, limit=5)
    if stm_memories:
        stm_formatted = "Recent conversations:\n"
        for msg in stm_memories:
            speaker = msg.get('speaker', 'Unknown')
            content = msg.get('content', '')
            stm_formatted += f"- {speaker}: {content}\n"
        memory_parts.append(stm_formatted)

    # 2. Retrieve episodic memories (vector search)
    episodic_manager = EpisodicMemoryManager()
    try:
        episodic_memories = await episodic_manager.retrieve_relevant(
            agent_id=agent.persona.agent_id,
            query=query,
            top_k=top_k
        )
        if episodic_memories:
            episodic_formatted = "Relevant past memories:\n"
            for mem in episodic_memories:
                day_num = mem.get('day_number', '?')
                summary = mem.get('summary', '')
                participants_list = mem.get('participants', [])
                mem_type = mem.get('memory_type', 'conversation')
                episodic_formatted += f"- Day {day_num} ({mem_type}): {summary}"
                if participants_list:
                    episodic_formatted += f" (with {', '.join(participants_list)})"
                episodic_formatted += "\n"
            memory_parts.append(episodic_formatted)
    finally:
        episodic_manager.close()

    # 3. Retrieve semantic memory (beliefs)
    semantic_manager = SemanticMemoryManager()
    semantic = semantic_manager.load_semantic_memory(agent.persona.agent_id)
    if semantic:
        semantic_formatted = "Your beliefs:\n"

        # Trustworthiness
        trust = semantic.core_beliefs.get('trustworthiness', {})
        if trust:
            semantic_formatted += "Trust levels:\n"
            for agent_id, level in trust.items():
                semantic_formatted += f"  - {agent_id}: {level:.2f}\n"

        # Role suspicions
        suspicions = semantic.core_beliefs.get('role_suspicions', {})
        if suspicions:
            semantic_formatted += "Role suspicions:\n"
            for agent_id, suspicion in suspicions.items():
                is_suspicious = suspicion.get('is_suspicious', False)
                confidence = suspicion.get('confidence', 0.0)
                if is_suspicious:
                    semantic_formatted += f"  - {agent_id}: suspicious (confidence: {confidence:.2f})\n"

        # Strategic insights
        if semantic.strategic_insights:
            semantic_formatted += "Strategic insights:\n"
            for insight in semantic.strategic_insights:
                semantic_formatted += f"  - {insight}\n"

        memory_parts.append(semantic_formatted)

    # 4. Add location-specific context
    if location:
        if location == "Tower":
            context_note = "\nCONTEXT: You are in the Tower with fellow traitors. You have full access to all your memories about all players, but remember only traitors are in this room."
        elif location == "Breakfast":
            victim = participants[0] if participants else "someone"  # Simplified
            context_note = f"\nCONTEXT: You are at breakfast. {victim} was murdered last night. You have full access to all your memories about all players as you react to this news."
        elif location == "Private Conversation":
            others = [p for p in (participants or []) if p != agent.persona.agent_id]
            others_str = ', '.join(others) if others else 'no one'
            context_note = f"\nCONTEXT: You are in a private conversation with {others_str}. You have full access to all your memories about all players, but only the people in this room can hear you."
        elif location == "Round Table":
            context_note = "\nCONTEXT: You are at the Round Table with all agents. You have full access to all your memories as you discuss with everyone."
        else:
            context_note = f"\nCONTEXT: You are at {location}."

        memory_parts.append(context_note)

    # Combine all parts
    if not memory_parts:
        return "No memories available."

    return "\n".join(memory_parts)
```

### 2. Update Prompt Building

**File**: [`src/llm/prompts.py`](src/llm/prompts.py:8-108)

**Changes**: Modify [`build_agent_prompt()`](src/llm/prompts.py:8-108) to accept pre-formatted contextual memories

**Current Implementation**:
```python
def build_agent_prompt(
    persona: Persona,
    memories: str,  # Already accepts formatted memories
    game_state: Dict[str, Any],
    location: Optional[str] = None,
    participants: Optional[List[str]] = None,
    participant_names: Optional[Dict[str, str]] = None
) -> str:
```

**Status**: ✅ Already compatible - no changes needed

The `memories` parameter already accepts a formatted string, so the new `retrieve_contextual_memories()` method can be used directly.

### 3. Update Orchestrator

**File**: [`src/conversation/orchestrator.py`](src/conversation/orchestrator.py:68-127)

**Changes**: Modify [`get_agent_response()`](src/conversation/orchestrator.py:68-127) to use contextual memory retrieval

**Current Implementation** (lines 94-103):
```python
# Build system prompt
memories = self.memory_manager.format_stm_for_prompt(agent, limit=5)
system_prompt = build_agent_prompt(
    agent.persona,
    memories,
    game_state,
    location=location,
    participants=participants,
    participant_names=participant_names
)
```

**New Implementation**:
```python
# Build system prompt with contextual memories
query = f"Respond to conversation in {location or 'current location'}"
memories = await self.memory_manager.retrieve_contextual_memories(
    agent=agent,
    query=query,
    location=location,
    participants=participants,
    day=game_state.get('day'),
    top_k=5
)
system_prompt = build_agent_prompt(
    agent.persona,
    memories,
    game_state,
    location=location,
    participants=participants,
    participant_names=participant_names
)
```

**Changes Required**:
1. Make `get_agent_response()` async (already is)
2. Call `retrieve_contextual_memories()` instead of `format_stm_for_prompt()`
3. Pass location and participants to memory retrieval

**Impact on Conversation Methods**:

All conversation methods call `get_agent_response()`, so they will automatically benefit from contextual memory retrieval:
- [`run_round_robin()`](src/conversation/orchestrator.py:129-191) ✅ Already passes location
- [`run_one_on_one()`](src/conversation/orchestrator.py:193-247) ⚠️ Needs location parameter
- [`run_tower_conversation()`](src/conversation/orchestrator.py:329-455) ✅ Already passes location
- [`run_breakfast_conversation()`](src/conversation/orchestrator.py:457-536) ✅ Already passes location

**Update for `run_one_on_one()`**:
Add location parameter and pass to `get_agent_response()`:
```python
async def run_one_on_one(
    self,
    agent1: Agent,
    agent2: Agent,
    conversation: Conversation,
    rounds: int = 1,
    game_state: Optional[Dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.7,
    location: Optional[str] = "Private Conversation"  # NEW
) -> AsyncGenerator[Dict[str, Any], None]:
    # ... existing code ...
    response = await self.get_agent_response(
        agent,
        conversation.messages,
        game_state,
        max_tokens,
        temperature,
        location=location,  # NEW
        participants=[agent1.persona.agent_id, agent2.persona.agent_id]  # NEW
    )
```

## Testing Strategy

### Unit Tests

**File**: `tests/test_context_aware_memory_retrieval.py` (new)

**Test Cases**:

1. **test_retrieve_contextual_memories_with_stm_only**
   - Agent with only STM, no episodic/semantic
   - Verify STM is formatted correctly
   - Verify no errors with missing memory tiers

2. **test_retrieve_contextual_memories_with_all_tiers**
   - Agent with STM, episodic, and semantic memories
   - Verify all three tiers are included
   - Verify formatting is correct

3. **test_retrieve_contextual_memories_tower_location**
   - Location = "Tower"
   - Verify Tower-specific context is included
   - Verify traitor-only context is mentioned

4. **test_retrieve_contextual_memories_breakfast_location**
   - Location = "Breakfast"
   - Verify victim is mentioned in context
   - Verify murder reveal context is included

5. **test_retrieve_contextual_memories_private_location**
   - Location = "Private Conversation"
   - Verify participants are mentioned
   - Verify privacy context is included

6. **test_retrieve_contextual_memories_round_table_location**
   - Location = "Round Table"
   - Verify broadcast context is included
   - Verify all agents context is mentioned

7. **test_retrieve_contextual_memories_with_empty_query**
   - Empty query string
   - Should still retrieve STM and semantic
   - Episodic may return empty

8. **test_retrieve_contextual_memories_with_no_location**
   - No location parameter
   - Should still format memories
   - No location-specific context

9. **test_retrieve_contextual_memories_with_no_participants**
   - No participants parameter
   - Should still format memories
   - No participant-specific context

10. **test_retrieve_contextual_memories_custom_top_k**
    - Different top_k values (1, 3, 10)
    - Verify correct number of episodic memories
    - Verify formatting handles variable counts

### Integration Tests

**File**: `tests/test_context_awareness_integration.py` (new)

**Test Cases**:

1. **test_context_awareness_in_tower_conversation**
   - Run Tower conversation
   - Verify traitors receive contextual memories
   - Verify Tower location context in prompts
   - Verify agents can access all memories while roleplaying appropriately

2. **test_context_awareness_in_breakfast_conversation**
   - Run Breakfast conversation
   - Verify all agents receive contextual memories
   - Verify murder victim context in prompts
   - Verify agents react appropriately to murder

3. **test_context_awareness_in_private_conversation**
   - Run 1-on-1 private conversation
   - Verify both agents receive contextual memories
   - Verify privacy context in prompts
   - Verify agents reference appropriate memories

4. **test_context_awareness_in_round_table**
   - Run Round Table conversation
   - Verify all agents receive contextual memories
   - Verify broadcast context in prompts
   - Verify agents use full memory access

5. **test_context_awareness_with_no_episodic_memory**
   - New agent with no episodic memories
   - Verify STM and semantic still retrieved
   - Verify no errors with missing episodic

6. **test_context_awareness_with_no_semantic_memory**
   - Agent with no semantic memory
   - Verify STM and episodic still retrieved
   - Verify no errors with missing semantic

7. **test_context_awareness_across_multiple_days**
   - Run conversations across multiple days
   - Verify episodic memories accumulate
   - Verify semantic memory evolves
   - Verify agents reference past events appropriately

8. **test_context_awareness_with_dead_agents**
   - Kill some agents
   - Verify alive agents still access memories of dead agents
   - Verify dead agents don't participate
   - Verify memory access is preserved

### Edge Case Tests

1. **test_empty_stm_with_episodic_and_semantic**
   - Agent with no STM but has episodic/semantic
   - Should still format episodic and semantic

2. **test_all_memory_tiers_empty**
   - New agent with no memories at all
   - Should return "No memories available."

3. **test_query_with_special_characters**
   - Query with quotes, newlines, etc.
   - Should handle gracefully

4. **test_location_with_invalid_value**
   - Unknown location string
   - Should still format memories
   - Should include generic context

5. **test_participants_with_dead_agent**
   - Dead agent ID in participants list
   - Should still include in context
   - Agent can reference memories about dead agent

## File Changes Summary

### New Files

1. `tests/test_context_aware_memory_retrieval.py` - Unit tests for context-aware memory retrieval
2. `tests/test_context_awareness_integration.py` - Integration tests for context awareness

### Modified Files

1. `src/agents/memory_manager.py`
   - Add `retrieve_contextual_memories()` method
   - Import EpisodicMemoryManager and SemanticMemoryManager

2. `src/conversation/orchestrator.py`
   - Update `get_agent_response()` to use `retrieve_contextual_memories()`
   - Update `run_one_on_one()` to accept and pass location parameter

### No Changes Needed

1. `src/llm/prompts.py` - Already compatible with contextual memories
2. `src/agents/episodic_memory_manager.py` - Already has retrieval methods
3. `src/agents/semantic_memory_manager.py` - Already has retrieval methods
4. `src/models/memory.py` - Already has all necessary models

## Success Criteria

✅ Agents can retrieve memories from all three tiers (STM, episodic, semantic)
✅ Location context is included in memory retrieval
✅ Participant context is included in memory retrieval
✅ Agents have full access to all accumulated memories
✅ System trusts LLM to roleplay appropriately with full memory access
✅ Tower conversations include traitor-only context
✅ Breakfast conversations include murder victim context
✅ Private conversations include privacy context
✅ Round Table conversations include broadcast context
✅ All conversation types use contextual memory retrieval
✅ No errors when memory tiers are missing
✅ Tests cover all scenarios and edge cases
✅ Integration tests verify end-to-end context awareness

## Implementation Order

1. **Implement `retrieve_contextual_memories()` in MemoryManager**
   - Add method to `src/agents/memory_manager.py`
   - Implement STM retrieval
   - Implement episodic retrieval
   - Implement semantic retrieval
   - Add location-specific context
   - Format and combine all memories

2. **Update Orchestrator to use contextual memories**
   - Modify `get_agent_response()` to call `retrieve_contextual_memories()`
   - Update `run_one_on_one()` to accept location parameter

3. **Write unit tests**
   - Create `tests/test_context_aware_memory_retrieval.py`
   - Test all memory tier combinations
   - Test all location types
   - Test edge cases

4. **Write integration tests**
   - Create `tests/test_context_awareness_integration.py`
   - Test all conversation types with context awareness
   - Test multi-day scenarios
   - Test with dead agents

5. **Run all tests**
   - Run new tests to verify implementation
   - Run existing tests to ensure no regressions
   - Fix any issues found

6. **Documentation**
   - Update implementation plan with completion status
   - Document context awareness behavior
   - Add usage examples

## Open Questions

1. **Query Generation**: What query should be used for episodic retrieval?
   - Option A: Use location + conversation type (e.g., "Tower conversation")
   - Option B: Use recent conversation history
   - Option C: Use a generic query based on context
   - **Decision**: Use location + conversation type for simplicity

2. **Top-k Default**: What's the optimal default for episodic retrieval?
   - Current plan: 5 memories
   - Could be configurable via config
   - **Decision**: Start with 5, make configurable if needed

3. **Memory Formatting**: How should memories be formatted?
   - Current plan: Separate sections for each tier
   - Could be more concise or more detailed
   - **Decision**: Current plan is clear and readable

4. **Location Context**: Should location context be in memories or separate?
   - Current plan: Include in memory string
   - Could be separate parameter to prompt builder
   - **Decision**: Include in memory string for simplicity

## Dependencies

### Required Components (Already Implemented)

- ✅ [`EpisodicMemoryManager`](src/agents/episodic_memory_manager.py:11-376) - Vector search retrieval
- ✅ [`SemanticMemoryManager`](src/agents/semantic_memory_manager.py:9-455) - Belief retrieval
- ✅ [`MemoryManager`](src/agents/memory_manager.py:10-213) - STM retrieval
- ✅ [`build_agent_prompt()`](src/llm/prompts.py:8-108) - Prompt building with location/participants
- ✅ [`ConversationOrchestrator`](src/conversation/orchestrator.py:14-536) - Conversation orchestration

### No New Dependencies Required

All necessary components are already implemented. This task is about integrating them.

## Risks & Mitigations

### Risk 1: Performance Impact

**Risk**: Retrieving from all three memory tiers may be slow

**Mitigation**:
- Episodic retrieval uses vector search (already optimized)
- Semantic retrieval is simple JSON load (fast)
- STM retrieval is list slicing (very fast)
- Total should be < 100ms per agent

### Risk 2: Token Usage

**Risk**: Full memory access may increase token usage significantly

**Mitigation**:
- Limit STM to 5 messages (already done)
- Limit episodic to top-k=5 (configurable)
- Semantic memory is concise (trust levels, insights)
- Monitor token usage and adjust limits if needed

### Risk 3: Context Overload

**Risk**: Too much context may confuse the LLM

**Mitigation**:
- Clear separation between memory tiers
- Location-specific guidance helps LLM focus
- Trust LLM to use appropriate memories
- Monitor LLM responses for confusion

### Risk 4: Missing Memory Tiers

**Risk**: New agents may not have episodic/semantic memories

**Mitigation**:
- Handle missing tiers gracefully (return empty strings)
- No errors when tiers are missing
- Tests verify this behavior

## Next Steps

1. Review this implementation plan
2. Approve or refine as needed
3. Switch to Code mode to implement
4. Run tests after implementation
5. Verify all success criteria are met
