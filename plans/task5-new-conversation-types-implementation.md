# Task 5: New Conversation Types - Implementation Plan

## Overview

This task implements two new conversation types for Phase 2:
- **Tower**: Traitors-only conversations for strategy and murder decisions
- **Breakfast**: All agents react to murder reveal

## Requirements from Phase 2 Implementation Plan

### 5.1 Extend ConversationType Enum
- **File**: `src/models/conversation.py`
- **Add**: `TOWER = "tower"`, `BREAKFAST = "breakfast"`

### 5.2 Implement Tower Conversation
- **File**: `src/conversation/orchestrator.py` (extend)
- **Method**: `run_tower_conversation(agents: List[Agent], conversation: Conversation, ...)`
- **Features**:
  - Only traitors participate
  - System prompt: "You are in the Tower with your fellow traitors. Discuss your deception strategies and decide who to murder tonight."
  - Memory impact: Only traitors' STM updated
  - Output: Murder target selection

### 5.3 Implement Breakfast Conversation
- **File**: `src/conversation/orchestrator.py` (extend)
- **Method**: `run_breakfast_conversation(agents: List[Agent], victim: str, ...)`
- **Features**:
  - All alive agents participate
  - System prompt: "You are at breakfast. {victim} was found murdered last night. React to this news."
  - Memory impact: All agents' STM updated
  - Sequential reactions (not round-robin)

### 7.1 Add Location Context to Prompts
- **File**: `src/llm/prompts.py` (extend)
- **Update**: `build_agent_prompt()` function
- **Add**:
  - `location`: str (e.g., "Tower", "Breakfast", "Private Conversation")
  - `participants`: List[str] (who's actually in the room)
  - Context-aware instructions based on location

### 7.2 Implement Participant Filtering
- **File**: `src/agents/memory_manager.py` (extend)
- **Method**: `filter_memories_by_context(stm: List[Dict], conversation_type: str, participants: List[str])`
- **Logic**:
  - Tower conversations: Only show memories from other traitors
  - Breakfast: Show all memories, but mark murder victim
  - Private: Only show memories involving current participants

### 7.3 Filter Dead Agents
- **File**: `src/conversation/orchestrator.py` (extend)
- **Update**: All conversation methods
- **Logic**: Filter `agent.is_alive == True` before any agent participation
- **Memory**: Dead agents' memories still accessible but they don't generate new responses

## Implementation Steps

### Step 1: Extend ConversationType Enum
**File**: `src/models/conversation.py`

Add two new enum values:
```python
class ConversationType(str, Enum):
    """Types of conversations."""
    USER_AGENT = "user_agent"
    AGENT_AGENT = "agent_agent"
    ROUND_TABLE = "round_table"
    TOWER = "tower"  # NEW
    BREAKFAST = "breakfast"  # NEW
```

**Test**: Verify enum values exist and are accessible

---

### Step 2: Add Location and Participant Context to Prompts
**File**: `src/llm/prompts.py`

Modify `build_agent_prompt()` to accept location and participants:
```python
def build_agent_prompt(
    persona: Persona,
    memories: str,
    game_state: Dict[str, Any],
    location: Optional[str] = None,
    participants: Optional[List[str]] = None
) -> str:
```

Add location-specific instructions:
- Tower: "You are in the Tower with your fellow traitors. Only traitors are present. Discuss your deception strategies and decide who to murder tonight."
- Breakfast: "You are at breakfast. A murder has been revealed. React to this news with the other agents."
- Private: "You are in a private conversation with {participants}. Only you and the other participant can hear this conversation."

Add participant list to prompt context.

**Test**: Verify prompts include location and participant information

---

### Step 3: Implement Tower Conversation Method
**File**: `src/conversation/orchestrator.py`

Add method to `ConversationOrchestrator`:
```python
async def run_tower_conversation(
    self,
    agents: List[Agent],
    conversation: Conversation,
    rounds: int = 2,
    game_state: Optional[Dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.7
) -> AsyncGenerator[Dict[str, Any], None]:
    """Run a Tower conversation (traitors only).

    Args:
        agents: List of all agents
        conversation: Conversation to run
        rounds: Number of discussion rounds
        game_state: Current game state
        max_tokens: Maximum tokens per response
        temperature: Sampling temperature

    Yields:
        Each message as it's generated

    Returns:
        Murder target (str) after conversation
    """
```

**Implementation Details**:
1. Filter agents to only include traitors who are alive
2. Validate at least 2 traitors are alive
3. For each round, each traitor speaks once
4. Use location="Tower" in prompts
5. Only update traitors' STM
6. After conversation, extract murder target from final messages

**Test Cases**:
- Tower conversation with 2 traitors
- Tower conversation with 3 traitors
- Tower conversation fails with 1 traitor
- Tower conversation filters out dead traitors
- Tower conversation filters out faithful agents
- Only traitors' STM is updated
- Murder target is extracted from conversation

---

### Step 4: Implement Breakfast Conversation Method
**File**: `src/conversation/orchestrator.py`

Add method to `ConversationOrchestrator`:
```python
async def run_breakfast_conversation(
    self,
    agents: List[Agent],
    victim_id: str,
    conversation: Conversation,
    game_state: Optional[Dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.7
) -> AsyncGenerator[Dict[str, Any], None]:
    """Run a Breakfast conversation (murder reveal).

    Args:
        agents: List of all agents
        victim_id: ID of murdered agent
        conversation: Conversation to run
        game_state: Current game state
        max_tokens: Maximum tokens per response
        temperature: Sampling temperature

    Yields:
        Each message as it's generated
    """
```

**Implementation Details**:
1. Filter agents to only include alive agents
2. Each agent reacts once (sequential, not round-robin)
3. Use location="Breakfast" in prompts
4. Include victim information in prompt
5. Update all alive agents' STM
6. Mark victim as dead in game state

**Test Cases**:
- Breakfast conversation with 5 agents
- Breakfast conversation filters out dead agents
- Breakfast conversation includes victim information
- All alive agents participate
- All alive agents' STM is updated
- Sequential reactions (not round-robin)

---

### Step 5: Implement Participant Filtering for Memories
**File**: `src/agents/memory_manager.py`

Add method to `MemoryManager`:
```python
def filter_memories_by_context(
    self,
    stm: List[Dict[str, Any]],
    conversation_type: str,
    participants: List[str]
) -> List[Dict[str, Any]]:
    """Filter memories based on conversation context.

    Args:
        stm: Short-term memory list
        conversation_type: Type of conversation
        participants: List of participant IDs

    Returns:
        Filtered memories
    """
```

**Filtering Logic**:
- Tower: Only show memories where speaker is in participants (traitors)
- Breakfast: Show all memories, but mark victim messages
- Private: Only show memories involving current participants
- Round Table: Show all memories

**Test Cases**:
- Tower filtering shows only traitor memories
- Breakfast filtering shows all memories
- Private filtering shows only participant memories
- Round Table filtering shows all memories

---

### Step 6: Verify Dead Agent Filtering in All Methods
**File**: `src/conversation/orchestrator.py`

Review and update all existing methods:
- `run_round_robin()`: Already filters alive agents (line 142)
- `run_one_on_one()`: Already filters alive agents (line 204)
- `run_user_conversation()`: N/A (single agent)
- `run_tower_conversation()`: Will filter alive traitors
- `run_breakfast_conversation()`: Will filter alive agents

**Test Cases**:
- Dead agents don't speak in round-robin
- Dead agents don't speak in 1-on-1
- Dead agents don't speak in Tower
- Dead agents don't speak in Breakfast
- Dead agents' memories are still accessible

---

## Test Plan

### Unit Tests

#### Test 1: ConversationType Enum Extension
**File**: `tests/test_conversation_types.py` (new)
- Test TOWER enum value exists
- Test BREAKFAST enum value exists
- Test all enum values are unique

#### Test 2: Tower Conversation
**File**: `tests/test_tower_conversation.py` (new)
- Test Tower conversation with 2 traitors
- Test Tower conversation with 3 traitors
- Test Tower conversation fails with 1 traitor
- Test Tower conversation filters out faithful agents
- Test Tower conversation filters out dead traitors
- Test only traitors' STM is updated
- Test murder target extraction

#### Test 3: Breakfast Conversation
**File**: `tests/test_breakfast_conversation.py` (new)
- Test Breakfast conversation with multiple agents
- Test Breakfast conversation filters out dead agents
- Test Breakfast conversation includes victim information
- Test all alive agents participate
- Test all alive agents' STM is updated
- Test sequential reactions

#### Test 4: Location Context in Prompts
**File**: `tests/test_location_context.py` (new)
- Test Tower location in prompt
- Test Breakfast location in prompt
- Test Private location in prompt
- Test participant list in prompt

#### Test 5: Participant Filtering
**File**: `tests/test_participant_filtering.py` (new)
- Test Tower filtering (traitors only)
- Test Breakfast filtering (all memories)
- Test Private filtering (participants only)
- Test Round Table filtering (all memories)

### Integration Tests

#### Test 6: Tower Conversation End-to-End
**File**: `tests/test_tower_integration.py` (new)
- Create session with traitors and faithful agents
- Run Tower conversation
- Verify only traitors participated
- Verify only traitors' STM updated
- Verify murder target selected

#### Test 7: Breakfast Conversation End-to-End
**File**: `tests/test_breakfast_integration.py` (new)
- Create session with agents
- Set murder victim
- Run Breakfast conversation
- Verify all alive agents reacted
- Verify all alive agents' STM updated
- Verify victim information in prompts

#### Test 8: Dead Agent Filtering Across All Conversations
**File**: `tests/test_dead_agent_filtering.py` (new)
- Create session with agents
- Kill some agents
- Run round-robin conversation
- Run Tower conversation
- Run Breakfast conversation
- Verify dead agents never speak
- Verify dead agents' memories accessible

---

## Data Flow Diagrams

### Tower Conversation Flow

```mermaid
sequenceDiagram
    participant User
    participant API
    participant CO
    participant MM
    participant LLM
    
    User->>API: Start Tower conversation
    API->>CO: run_tower_conversation(agents)
    CO->>CO: Filter for alive traitors
    CO->>MM: Get traitors' STM
    
    loop Discussion rounds
        loop Each traitor
            CO->>LLM: Generate response (location=Tower)
            LLM-->>CO: Response
            CO->>MM: Add to traitor's STM
            CO-->>User: Stream message
        end
    end
    
    CO->>LLM: Extract murder target
    LLM-->>CO: victim_id
    CO-->>API: Return victim_id
    API-->>User: Murder target selected
```

### Breakfast Conversation Flow

```mermaid
sequenceDiagram
    participant User
    participant API
    participant CO
    participant MM
    participant LLM
    
    User->>API: Start Breakfast conversation
    API->>CO: run_breakfast_conversation(agents, victim)
    CO->>CO: Filter for alive agents
    CO->>MM: Get agents' STM
    
    loop Each alive agent
        CO->>LLM: Generate response (location=Breakfast, victim=X)
        LLM-->>CO: Response
        CO->>MM: Add to agent's STM
        CO-->>User: Stream message
    end
    
    CO-->>API: Conversation complete
    API-->>User: All agents reacted
```

---

## Success Criteria

- ✅ ConversationType enum includes TOWER and BREAKFAST
- ✅ Tower conversations only include alive traitors
- ✅ Tower conversations use Tower-specific prompts
- ✅ Tower conversations select murder target
- ✅ Breakfast conversations include all alive agents
- ✅ Breakfast conversations use Breakfast-specific prompts
- ✅ Breakfast conversations include victim information
- ✅ Location context is included in all prompts
- ✅ Participant filtering works correctly
- ✅ Dead agents never participate in any conversation
- ✅ All tests pass (unit and integration)

---

## Open Questions

1. **Murder Target Extraction**: Should this be done via LLM parsing of final messages, or a separate prompt call?
   - **Decision**: Use separate prompt call after conversation for clarity

2. **Tower Conversation Rounds**: How many rounds should Tower conversations have?
   - **Decision**: Default to 2 rounds, configurable via parameter

3. **Breakfast Reaction Order**: Should agents react in random order or fixed order?
   - **Decision**: Fixed order (agent list order) for consistency

4. **Murder Victim Status**: When should victim be marked as dead?
   - **Decision**: After Breakfast conversation completes

---

## Dependencies

### Existing Code
- `src/models/conversation.py` - ConversationType enum
- `src/conversation/orchestrator.py` - ConversationOrchestrator
- `src/llm/prompts.py` - Prompt building functions
- `src/agents/memory_manager.py` - MemoryManager
- `src/models/agent.py` - Agent and Role models

### New Files
- `tests/test_conversation_types.py` - ConversationType enum tests
- `tests/test_tower_conversation.py` - Tower conversation unit tests
- `tests/test_breakfast_conversation.py` - Breakfast conversation unit tests
- `tests/test_location_context.py` - Location context tests
- `tests/test_participant_filtering.py` - Participant filtering tests
- `tests/test_tower_integration.py` - Tower integration tests
- `tests/test_breakfast_integration.py` - Breakfast integration tests
- `tests/test_dead_agent_filtering.py` - Dead agent filtering tests

---

## Implementation Order

1. Extend ConversationType enum (5 minutes)
2. Add location and participant context to prompts (15 minutes)
3. Implement Tower conversation method (30 minutes)
4. Implement Breakfast conversation method (30 minutes)
5. Implement participant filtering (15 minutes)
6. Write unit tests for ConversationType (10 minutes)
7. Write unit tests for Tower conversation (30 minutes)
8. Write unit tests for Breakfast conversation (30 minutes)
9. Write unit tests for location context (15 minutes)
10. Write unit tests for participant filtering (20 minutes)
11. Write integration tests for Tower (30 minutes)
12. Write integration tests for Breakfast (30 minutes)
13. Write integration tests for dead agent filtering (20 minutes)
14. Run all tests and fix issues (30 minutes)
15. Documentation (15 minutes)

**Total Estimated Time**: ~5 hours

---

## Next Steps

1. Review this plan and approve
2. Switch to Code mode to implement
3. Follow implementation order
4. Run tests after each step
5. Address any issues found
6. Complete documentation
