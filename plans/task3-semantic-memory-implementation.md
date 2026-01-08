# Task 3: Semantic Memory System Implementation Plan

## Overview

This task implements the semantic memory system for agents, which stores persistent beliefs, personality drift tracking, and strategic insights. Semantic memory represents an agent's long-term knowledge and beliefs about the game and other players.

## Architecture

### SemanticMemory Model

The `SemanticMemory` model will store:
- **agent_id**: Unique identifier for the agent
- **core_beliefs**: Dictionary containing:
  - `trustworthiness`: Dict mapping agent_id → float (0.0 to 1.0)
  - `role_suspicions`: Dict mapping agent_id → Dict with suspicion details
- **personality_drift**: Dict mapping axis name → list of {day, value, trigger}
- **strategic_insights**: List of learned patterns and insights
- **last_updated**: Day number when semantic memory was last updated

### Storage Strategy

- **Format**: JSON files per agent
- **Location**: `data/semantic_memory/{agent_id}.json`
- **Rationale**: Human-readable, flexible schema, git-friendly, simple backup

### SemanticMemoryManager

The manager will provide:
- Load/save semantic memory from/to JSON
- Update core beliefs about other agents
- Record personality drift over time
- Add strategic insights
- Retrieve belief about specific agents
- Get personality drift history

## Implementation Steps

### Step 1: Create SemanticMemory Model

**File**: `src/models/memory.py`

Add the `SemanticMemory` Pydantic model with:
- Required fields: agent_id, core_beliefs, personality_drift, strategic_insights, last_updated
- Validation for trustworthiness values (0.0 to 1.0)
- Validation for personality drift structure
- Default values for new agents

### Step 2: Add Configuration

**File**: `src/config.py`

Add:
- `SEMANTIC_MEMORY_DIR: str = "semantic_memory"`

### Step 3: Extend JSONStore

**File**: `src/storage/json_store.py`

Add methods:
- `save_semantic_memory(agent_id: str, data: Dict[str, Any])`
- `load_semantic_memory(agent_id: str) -> Optional[Dict[str, Any]]`
- `delete_semantic_memory(agent_id: str) -> bool`
- Update `_ensure_directories()` to create semantic_memory directory

### Step 4: Create SemanticMemoryManager

**File**: `src/agents/semantic_memory_manager.py` (new)

Implement methods:
- `__init__(store: Optional[JSONStore] = None)`
- `load_semantic_memory(agent_id: str) -> SemanticMemory`
- `save_semantic_memory(semantic: SemanticMemory) -> None`
- `update_beliefs(agent_id: str, new_beliefs: Dict[str, Any]) -> None`
- `record_personality_drift(agent_id: str, axis: str, value: float, trigger: str, day: int) -> None`
- `add_strategic_insight(agent_id: str, insight: str) -> None`
- `get_belief_about(agent_id: str, target_id: str) -> Optional[float]`
- `get_personality_drift(agent_id: str, axis: str) -> List[Dict[str, Any]]`
- `initialize_semantic_memory(agent_id: str, other_agent_ids: List[str]) -> SemanticMemory`

### Step 5: Write Unit Tests

**File**: `tests/test_semantic_memory_model.py`

Test cases:
- Model creation with valid data
- Model validation (trustworthiness range, drift structure)
- Default values
- Serialization/deserialization
- Field validation

**File**: `tests/test_semantic_memory_manager.py`

Test cases:
- Load/save semantic memory
- Initialize semantic memory for new agents
- Update beliefs about other agents
- Record personality drift
- Add strategic insights
- Retrieve belief about specific agent
- Get personality drift history
- Edge cases (non-existent agent, invalid data)

### Step 6: Write Integration Tests

**File**: `tests/test_semantic_memory_integration.py`

Test scenarios:
- Full workflow: initialize → update beliefs → record drift → save → load
- Multiple agents with different belief structures
- Personality drift tracking over multiple days
- Strategic insights accumulation
- Data persistence across sessions

## Data Structures

### SemanticMemory JSON Structure

```json
{
  "agent_id": "agent_123",
  "core_beliefs": {
    "trustworthiness": {
      "agent_456": 0.7,
      "agent_789": 0.3
    },
    "role_suspicions": {
      "agent_456": {
        "is_suspicious": false,
        "confidence": 0.2,
        "evidence": []
      },
      "agent_789": {
        "is_suspicious": true,
        "confidence": 0.8,
        "evidence": ["Acted nervous", "Changed story"]
      }
    }
  },
  "personality_drift": {
    "openness": [
      {"day": 1, "value": 0.5, "trigger": "Initial state"},
      {"day": 3, "value": 0.6, "trigger": "Successful deception"},
      {"day": 5, "value": 0.7, "trigger": "Traitor revelation"}
    ],
    "neuroticism": [
      {"day": 2, "value": 0.6, "trigger": "Suspicion cast"}
    ]
  },
  "strategic_insights": [
    "Traitors tend to speak less in large groups",
    "Faithful agents are more likely to accuse early",
    "Tower conversations are critical for traitor coordination"
  ],
  "last_updated": 5
}
```

## Testing Strategy

### Unit Tests
- Focus on model validation and manager methods
- Mock file I/O for manager tests
- Test edge cases and error conditions

### Integration Tests
- Test full workflows with actual file I/O
- Use temporary directories for test data
- Verify data persistence

### Test Coverage Goals
- Model validation: 100%
- Manager methods: 90%+
- Integration scenarios: All major workflows

## Success Criteria

- ✅ SemanticMemory model validates all fields correctly
- ✅ SemanticMemoryManager can load/save semantic memory
- ✅ Beliefs can be updated and retrieved
- ✅ Personality drift is tracked over time
- ✅ Strategic insights can be added and retrieved
- ✅ New agents can be initialized with default semantic memory
- ✅ All tests pass with >90% coverage

## Dependencies

- **Existing**: pydantic, json, pathlib
- **No new dependencies required**

## Integration Points

- Will be used by SleepConsolidationManager (Task 4)
- Will be used by ConversationOrchestrator for context
- Will be used by VotingSystem for decision-making

## Open Questions

1. **Belief initialization**: Should new agents start with neutral trust (0.5) or random values?
   - **Decision**: Neutral trust (0.5) for all agents initially

2. **Personality drift limits**: How much can beliefs change in one update?
   - **Decision**: No hard limits in Phase 2, but track all changes

3. **Strategic insights limit**: Should there be a maximum number of insights?
   - **Decision**: No limit in Phase 2, can add later if needed

## Next Steps

1. Implement SemanticMemory model
2. Add configuration
3. Extend JSONStore
4. Implement SemanticMemoryManager
5. Write comprehensive tests
6. Verify all tests pass
7. Document usage examples
