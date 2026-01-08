# Task 5: New Conversation Types - Completion Summary

## Overview

Task 5 successfully implemented two new conversation types for the AI Traitors game: **Tower** and **Breakfast**. These conversations are essential for the game's murder mechanics and provide location-aware, context-rich interactions between agents.

## Additional Enhancement: Agent Identity Awareness

During testing, we identified an issue where agents would sometimes accuse themselves or speak about themselves in the third person. We enhanced the prompt system to improve agent identity awareness:

### Changes Made
1. **Added Identity Section to Prompts**: Added explicit "YOUR IDENTITY" section in [`build_agent_prompt()`](src/llm/prompts.py:27-32) that clearly states:
   - Agent's name
   - Agent's ID
   - Agent's role

2. **Enhanced Participant Display**: Modified participant list display to show names instead of IDs when available, with clear "(YOU)" marker for the current agent:
   ```
   PARTICIPANTS IN THIS CONVERSATION: Agent1, Agent2, Agent3 (YOU)
   ```

3. **Added Self-Accusation Prevention**: Added explicit instruction in the INSTRUCTIONS section:
   ```
   - Remember who YOU are: {persona.name} (ID: {persona.agent_id})
   - NEVER accuse yourself or speak about yourself in third person
   ```

4. **Updated Orchestrator Methods**: Modified [`run_round_robin()`](src/conversation/orchestrator.py:126-185), [`run_tower_conversation()`](src/conversation/orchestrator.py:322-445), and [`run_breakfast_conversation()`](src/conversation/orchestrator.py:446-521) to:
   - Build participant name mappings (`{agent_id: agent_name}`)
   - Pass `participant_names` to prompt building functions

5. **Updated Prompt Wrapper Functions**: Modified [`build_tower_prompt()`](src/llm/prompts.py:407-427) and [`build_breakfast_prompt()`](src/llm/prompts.py:430-448) to accept and pass `participant_names` parameter

### Impact
These changes should significantly reduce instances of agents:
- Accusing themselves in conversations
- Speaking about themselves in third person
- Confusing their identity with other participants
- Making inappropriate references based on unclear participant lists

The enhanced identity awareness provides clearer context to the LLM about who the agent is and who else is in the conversation.

## Implementation Date

2026-01-08

## What Was Implemented

### 1. Extended ConversationType Enum

**File**: [`src/models/conversation.py`](src/models/conversation.py:17-23)

Added two new conversation types to the enum:
- `TOWER = "tower"`: Traitors-only strategy discussions
- `BREAKFAST = "breakfast"`: Murder reveal reactions

```python
class ConversationType(str, Enum):
    USER_AGENT = "user_agent"
    AGENT_AGENT = "agent_agent"
    ROUND_TABLE = "round_table"
    TOWER = "tower"  # NEW
    BREAKFAST = "breakfast"  # NEW
```

### 2. Location-Aware Prompt System

**File**: [`src/llm/prompts.py`](src/llm/prompts.py:1-323)

Enhanced the prompt building system to support location context and participant lists:

#### Modified `build_agent_prompt()` Function
- Added optional `location` parameter (str)
- Added optional `participants` parameter (List[str])
- Added location-specific instructions for each conversation type:
  - **Tower**: "You are in the Tower with your fellow traitors. Discuss your deception strategies and decide who to murder tonight."
  - **Breakfast**: "You are at breakfast. React to the news that {victim} was found murdered last night."
  - **Private**: "You are in a private conversation. Only you and the other participant(s) can hear each other."
  - **Round Table**: "You are at the round table. All agents are present and can hear your conversation."
- Added participant list display when provided

#### New Prompt Wrapper Functions
- `build_tower_prompt()`: Convenience wrapper for Tower conversations
- `build_breakfast_prompt(victim_name: str)`: Convenience wrapper for Breakfast conversations with victim info
- `build_murder_decision_prompt()`: Specialized prompt for selecting murder target after Tower discussion

### 3. Tower Conversation Implementation

**File**: [`src/conversation/orchestrator.py`](src/conversation/orchestrator.py:1-537)

Added `run_tower_conversation()` method with the following features:

#### Key Characteristics
- **Participants Only**: Filters to alive agents with `role == TRAITOR`
- **Minimum Requirement**: Raises `ValueError` if fewer than 2 alive traitors
- **Round-Robin Format**: Traitors speak in turn for specified number of rounds
- **Location Context**: Passes "Tower" as location to LLM
- **Participant Filtering**: Passes list of traitor agent IDs to LLM
- **Memory Impact**: Only traitors' STM is updated
- **Murder Decision**: After discussion, uses LLM to select murder target

#### Method Signature
```python
async def run_tower_conversation(
    self,
    agents: List[Agent],
    conversation: Conversation,
    rounds: int = 2,
    game_state: Optional[Dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.7
) -> AsyncGenerator[Dict[str, Any], None]
```

#### Output Format
Yields dictionaries with:
- Regular messages: `{"speaker": str, "content": str, "round": int, "timestamp": str}`
- Murder decision: `{"type": "murder_decision", "victim_id": str, "victim_name": str, "reasoning": str}`

#### Murder Decision Logic
1. Builds murder decision prompt with:
   - All traitor names and IDs
   - Summary of Tower discussion
   - Instructions to select target and provide reasoning
2. Sends to LLM with JSON output format
3. Parses JSON response to extract `target_name` and `reasoning`
4. Maps victim name to agent ID
5. Updates conversation's `murder_target` and `murder_target_name` fields
6. Falls back to random traitor selection if JSON parsing fails

### 4. Breakfast Conversation Implementation

**File**: [`src/conversation/orchestrator.py`](src/conversation/orchestrator.py:1-537)

Added `run_breakfast_conversation()` method with the following features:

#### Key Characteristics
- **All Alive Agents**: Includes all alive agents regardless of role
- **Sequential Reactions**: Agents react one at a time (not round-robin)
- **Victim Information**: Includes murder victim name in prompts
- **Location Context**: Passes "Breakfast" as location to LLM
- **Memory Impact**: All alive agents' STM is updated
- **Game State Updates**: Updates `murdered_this_night` and `murdered_this_night_name`

#### Method Signature
```python
async def run_breakfast_conversation(
    self,
    agents: List[Agent],
    victim_id: str,
    conversation: Conversation,
    game_state: Optional[Dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.7
) -> AsyncGenerator[Dict[str, Any], None]
```

#### Output Format
Yields dictionaries with:
- `{"speaker": str, "content": str, "timestamp": str}`

#### Victim Information
- Looks up victim name from agent list
- Includes victim name in prompt: "You are at breakfast. React to the news that {victim_name} was found murdered last night."
- Updates game state with victim info

### 5. Participant Filtering System

**File**: [`src/agents/memory_manager.py`](src/agents/memory_manager.py:1-277)

Added `filter_memories_by_context()` method to filter STM based on conversation type:

#### Filtering Rules
- **Tower**: Only show memories from participants (traitors)
- **Breakfast**: Show all memories (full disclosure)
- **Private**: Only show memories involving current participants
- **Round Table**: Show all memories (broadcast)
- **Unknown**: Default to showing all memories

#### Method Signature
```python
def filter_memories_by_context(
    self,
    stm: List[Dict[str, Any]],
    conversation_type: str,
    participants: List[str]
) -> List[Dict[str, Any]]
```

### 6. Dead Agent Filtering

Updated all conversation methods to filter out dead agents:

#### Modified Methods
- `run_round_robin()`: Added `alive_agents = [a for a in agents if a.is_alive]`
- `run_tower_conversation()`: Filters to alive traitors only
- `run_breakfast_conversation()`: Filters to alive agents only
- `run_one_on_one()`: Checks both agents are alive

#### Key Points
- Dead agents' memories remain accessible
- Dead agents never generate new responses
- Dead agents never participate in conversations
- Status is checked before each agent interaction

## Testing

### Test Coverage

Created 8 comprehensive test files with 60 total tests:

#### 1. [`tests/test_conversation_types.py`](tests/test_conversation_types.py:1-74) (8 tests)
- Tests TOWER and BREAKFAST enum values exist
- Tests all enum values are unique
- Tests enum iteration and comparison

#### 2. [`tests/test_location_context.py`](tests/test_location_context.py:1-180) (10 tests)
- Tests prompt generation with and without location
- Tests Tower, Breakfast, Private, and Round Table location contexts
- Tests participant list inclusion
- Tests Tower and Breakfast prompt wrapper functions

#### 3. [`tests/test_participant_filtering.py`](tests/test_participant_filtering.py:1-190) (10 tests)
- Tests Tower filtering (traitors only)
- Tests Breakfast filtering (all memories)
- Tests Private filtering (participants only)
- Tests Round Table filtering (all memories)
- Tests unknown conversation type (default to all)
- Tests empty STM handling
- Tests order preservation

#### 4. [`tests/test_tower_conversation.py`](tests/test_tower_conversation.py:1-298) (6 tests)
- Tests Tower with 2 traitors
- Tests Tower filters out faithful agents
- Tests Tower requires 2+ alive traitors
- Tests Tower with 3 traitors
- Tests only traitors' STM updated
- Tests custom rounds parameter
- Tests location and participants passed to LLM

#### 5. [`tests/test_breakfast_conversation.py`](tests/test_breakfast_conversation.py:1-298) (7 tests)
- Tests Breakfast with multiple agents
- Tests Breakfast filters out dead agents
- Tests Breakfast includes victim info
- Tests all alive agents' STM updated
- Tests sequential reactions (not round-robin)
- Tests Breakfast with all dead agents
- Tests Breakfast updates game state with victim info

#### 6. [`tests/test_dead_agent_filtering.py`](tests/test_dead_agent_filtering.py:1-350) (8 tests)
- Tests dead agents don't speak in round-robin
- Tests dead agents don't speak in Tower
- Tests dead agents don't speak in Breakfast
- Tests dead agents' memories still accessible
- Tests all dead agents in round-robin
- Tests all dead agents in Breakfast
- Tests dead agents in 1-on-1
- Tests dead agents across multiple conversation types

#### 7. [`tests/test_tower_integration.py`](tests/test_tower_integration.py:1-250) (4 tests)
- Tests complete Tower conversation flow
- Tests Tower with dead faithful agent
- Tests only traitors' STM updated
- Tests Tower with multiple rounds

#### 8. [`tests/test_breakfast_integration.py`](tests/test_breakfast_integration.py:1-250) (5 tests)
- Tests complete Breakfast conversation flow
- Tests Breakfast with dead victim
- Tests all alive agents' STM updated
- Tests sequential order
- Tests Breakfast with multiple dead agents
- Tests victim info in prompts

### Test Results

All 60 tests passed successfully:

```
============================== 60 passed in 0.30s ==============================
```

### Test Execution Command

```bash
uv run pytest tests/test_conversation_types.py tests/test_location_context.py tests/test_participant_filtering.py tests/test_tower_conversation.py tests/test_breakfast_conversation.py tests/test_dead_agent_filtering.py tests/test_tower_integration.py tests/test_breakfast_integration.py -v
```

## Usage Examples

### Tower Conversation

```python
from src.conversation.orchestrator import ConversationOrchestrator
from src.models.conversation import Conversation, ConversationType

# Create orchestrator
orchestrator = ConversationOrchestrator(llm_client, memory_manager)

# Create Tower conversation
tower_conv = Conversation(
    conversation_id="tower_1",
    conversation_type=ConversationType.TOWER,
    participants=["traitor1", "traitor2"],
    messages=[],
    status="active"
)

# Run Tower conversation
messages = []
async for msg in orchestrator.run_tower_conversation(
    agents=all_agents,
    conversation=tower_conv,
    rounds=2,
    game_state={"day": 2, "phase": "tower", "alive_players": []}
):
    messages.append(msg)
    if msg.get("type") == "murder_decision":
        print(f"Victim selected: {msg['victim_name']}")
        print(f"Reasoning: {msg['reasoning']}")
    else:
        print(f"{msg['speaker']}: {msg['content']}")
```

### Breakfast Conversation

```python
# Create Breakfast conversation
breakfast_conv = Conversation(
    conversation_id="breakfast_1",
    conversation_type=ConversationType.BREAKFAST,
    participants=["agent1", "agent2", "agent3"],
    messages=[],
    status="active"
)

# Run Breakfast conversation
messages = []
async for msg in orchestrator.run_breakfast_conversation(
    agents=all_agents,
    victim_id="victim_agent_id",
    conversation=breakfast_conv,
    game_state={"day": 2, "phase": "breakfast", "alive_players": []}
):
    messages.append(msg)
    print(f"{msg['speaker']}: {msg['content']}")
```

### Participant Filtering

```python
from src.agents.memory_manager import MemoryManager

memory_manager = MemoryManager()

# Filter STM for Tower conversation
filtered_stm = memory_manager.filter_memories_by_context(
    stm=agent.stm,
    conversation_type="tower",
    participants=["traitor1", "traitor2"]
)

# Filter STM for Private conversation
filtered_stm = memory_manager.filter_memories_by_context(
    stm=agent.stm,
    conversation_type="agent_agent",
    participants=["agent1", "agent2"]
)
```

## Integration with Game Flow

### Phase 2 Game Flow Integration

The new conversation types integrate seamlessly with the Phase 2 game flow:

1. **Tower Phase** (Night)
   - Occurs after Breakout phase
   - Only alive traitors participate
   - Traitors discuss strategy and select murder target
   - Murder decision stored in conversation object

2. **Breakfast Phase** (Morning)
   - Occurs after Tower phase
   - All alive agents participate
   - Murder victim revealed to all agents
   - Agents react sequentially to the news
   - Game state updated with victim info

3. **Vote Phase** (Afternoon)
   - Uses existing Round Table conversation
   - All alive agents vote to banish
   - Private ballots collected and revealed

4. **Sleep Phase** (Night)
   - Uses existing sleep consolidation
   - STM consolidated to episodic memory
   - Semantic memory updated every 2 days

### Data Flow

```
Tower Phase:
1. Filter agents → alive traitors only
2. Run round-robin discussion (N rounds)
3. Extract murder target via LLM
4. Update conversation.murder_target
5. Only traitors' STM updated

Breakfast Phase:
1. Filter agents → alive agents only
2. Get victim name from Tower decision
3. Run sequential reactions
4. Update game_state.murdered_this_night
5. All agents' STM updated
```

## Files Modified

### Core Implementation
1. [`src/models/conversation.py`](src/models/conversation.py:1-35) - Added TOWER and BREAKFAST enum values
2. [`src/llm/prompts.py`](src/llm/prompts.py:1-323) - Added location context and new prompt functions
3. [`src/conversation/orchestrator.py`](src/conversation/orchestrator.py:1-537) - Added Tower and Breakfast methods
4. [`src/agents/memory_manager.py`](src/agents/memory_manager.py:1-277) - Added participant filtering

### Test Files (New)
1. [`tests/test_conversation_types.py`](tests/test_conversation_types.py:1-74)
2. [`tests/test_location_context.py`](tests/test_location_context.py:1-180)
3. [`tests/test_participant_filtering.py`](tests/test_participant_filtering.py:1-190)
4. [`tests/test_tower_conversation.py`](tests/test_tower_conversation.py:1-298)
5. [`tests/test_breakfast_conversation.py`](tests/test_breakfast_conversation.py:1-298)
6. [`tests/test_dead_agent_filtering.py`](tests/test_dead_agent_filtering.py:1-350)
7. [`tests/test_tower_integration.py`](tests/test_tower_integration.py:1-250)
8. [`tests/test_breakfast_integration.py`](tests/test_breakfast_integration.py:1-250)

## Success Criteria Met

✅ **Tower conversations work with traitors only**
- Filters agents to alive traitors
- Requires minimum 2 alive traitors
- Round-robin discussion format
- Murder decision via LLM

✅ **Breakfast reveals murder victim to all agents**
- All alive agents participate
- Sequential reactions
- Victim info included in prompts
- Game state updated

✅ **Dead agents never participate in conversations**
- Filtered from all conversation types
- Memories remain accessible
- No new responses generated

✅ **Agents know their location and who's in the room**
- Location context passed to LLM
- Participant list included in prompts
- Location-specific instructions

✅ **Comprehensive test coverage**
- 60 tests across 8 test files
- All tests passing
- Unit, integration, and edge case coverage

## Key Design Decisions

### 1. Why Round-Robin for Tower but Sequential for Breakfast?
- **Tower**: Traitors need to coordinate strategy, so round-robin ensures equal participation
- **Breakfast**: Agents react to news individually, so sequential order allows natural flow

### 2. Why JSON Parsing for Murder Decision?
- Structured output ensures we get both target and reasoning
- Fallback to random selection prevents game-breaking errors
- Reasoning provides transparency for debugging

### 3. Why Filter STM by Conversation Type?
- **Tower**: Prevents traitors from accidentally revealing they know about faithful agents' conversations
- **Private**: Agents only remember what happened in that specific conversation
- **Breakfast**: Full disclosure creates dramatic tension

### 4. Why Update Game State in Breakfast?
- Centralizes murder victim information
- Makes victim info accessible to all game phases
- Enables future features (e.g., investigation phase)

## Future Enhancements

### Potential Improvements
1. **Murder Decision UI**: Visual interface for traitors to select victim
2. **Breakfast Reactions**: More sophisticated emotional responses based on relationships
3. **Tower Strategies**: Track and evaluate traitor coordination over time
4. **Murder Investigation**: Add phase where agents can investigate murder scene
5. **Victim Clues**: Leave clues at murder scene for agents to discover

### Integration with Task 6 (Voting System)
- Tower murder decisions influence voting
- Breakfast reactions affect suspicion levels
- Dead agents excluded from voting
- Murder victim info available during voting

## Open Questions

1. **Murder Decision Complexity**: Should Tower conversations include more strategic analysis before murder decision?
2. **Breakfast Emotions**: Should agents have emotional reactions beyond text (e.g., suspicion changes)?
3. **Tower Coordination**: How to measure traitor coordination quality over multiple games?
4. **Murder Clues**: Should murder victims leave clues for agents to discover?

## Conclusion

Task 5 successfully implemented Tower and Breakfast conversation types with comprehensive location awareness, participant filtering, and dead agent handling. All 60 tests pass, confirming the implementation meets the requirements. The new conversation types integrate seamlessly with the existing game flow and provide a solid foundation for the voting system (Task 6).

## Next Steps

Proceed to **Task 6: Voting System** to implement:
- Private ballot collection
- Vote revelation phase
- Banishment execution
- Integration with Tower murder decisions and Breakfast reactions
