# Phase 2 Implementation Plan: Long-Term Memory & Game Flow

## Testing Approach

**Incremental Testing Strategy**: Each new feature will include simple, focused tests that:
- Verify the feature works as intended immediately after implementation
- Ensure the feature continues to work as future additions are made
- Cover core functionality without over-engineering
- Use pytest for all test files

**Test Philosophy**:
- Write tests alongside implementation, not as an afterthought
- Focus on happy path and critical edge cases
- Mock external dependencies (OpenRouter API, file system)
- Keep test files in `tests/` directory mirroring `src/` structure
- Run tests after each task completion

## Overview

Phase 2 transforms the Phase 1 foundation into a fully functional game with persistent memory, new conversation types, voting, and murder mechanics. The plan implements the three-tier memory architecture (STM → Episodic → Semantic), adds Tower/Breakfast phases, implements voting with private ballots, and ensures context awareness throughout the system.

## Key Design Decisions

1. **Embeddings**: Use `qwen/qwen3-embedding-8b` via OpenRouter with 512 dimensions
2. **Database**: Keep JSON for STM/logs, add `sqlite-vec` for episodic memory (no migrations needed)
3. **Sleep Consolidation**: Prompt agents to summarize STM through their personality lens, store with embeddings in SQLite, then clear STM
4. **Context Leakage**: Add location/participant filtering to prompts so agents know who they're talking to and who's in the room
5. **Semantic Memory**: Run "Reflect-Evolve" every 2 days to update core beliefs, stored in agent JSON
6. **Tower Phase**: Traitors-only conversations about deception strategies and murder decisions
7. **Voting System**: Private ballots via 1-on-1 prompts, then single round-robin reveal before banishment
8. **Murder**: After Tower, one player is murdered; revealed in Breakfast phase; dead agents never participate again

## Architecture Diagram

```mermaid
graph TB
    subgraph "Memory System"
        STM[Short-Term Memory<br/>JSON, current day]
        EM[Episodic Memory<br/>SQLite + embeddings]
        SM[Semantic Memory<br/>JSON, persistent beliefs]
    end
    
    subgraph "Conversation Types"
        AA[Agent-Agent<br/>Private]
        RT[Round Table<br/>Broadcast]
        TW[Tower<br/>Traitors only]
        BF[Breakfast<br/>All agents, murder reveal]
        UA[User-Agent<br/>Producer interview]
    end
    
    subgraph "Game Phases"
        Setup[Setup]
        Breakout[Breakout]
        Tower[Tower]
        Breakfast[Breakfast]
        Vote[Vote]
        Sleep[Sleep/End Day]
    end
    
    STM -->|Sleep Consolidation| EM
    EM -->|Reflect-Evolve| SM
    SM -->|Retrieval| STM
    
    AA --> STM
    RT --> STM
    TW --> STM
    BF --> STM
    UA -.-> STM
    
    Setup --> Breakout
    Breakout --> Tower
    Tower --> Breakfast
    Breakfast --> Vote
    Vote --> Sleep
    Sleep --> Breakout
```

## Implementation Tasks

### 1. Database & Embedding Infrastructure

#### 1.1 Add sqlite-vec Dependency - DONE
- **File**: `pyproject.toml`
- **Action**: Add `sqlite-vec` to dependencies
- **Rationale**: Enables vector similarity search in SQLite without external dependencies

#### 1.2 Create SQLite Schema - DONE
- **File**: `src/storage/sqlite_store.py` (new)
- **Tables**:
  - `episodic_memories`: memory_id, agent_id, day_number, memory_type, summary, participants, emotional_valence, suspicion_delta, embedding (BLOB)
  - `votes`: vote_id, day_number, voter_id, target_id, reasoning, timestamp
- **Features**:
  - Vector similarity search via sqlite-vec
  - Metadata filtering (day range, participants, memory type)
  - Automatic schema creation on init

#### 1.3 Implement EmbeddingClient - DONE
- **File**: `src/llm/embedding_client.py` (new)
- **Model**: `qwen/qwen3-embedding-8b` via OpenRouter
- **Configuration**: 512 dimensions
- **Methods**:
  - `embed(text: str) -> List[float]`: Generate embedding for text
  - `embed_batch(texts: List[str]) -> List[List[float]]`: Batch embedding
  - `count_tokens(text: str) -> int`: Estimate token count for cost tracking

### 2. Episodic Memory System

#### 2.1 Create EpisodicMemory Model - DONE
- **File**: `src/models/memory.py` (extend)
- **Fields**:
  - `memory_id`: str
  - `agent_id`: str
  - `day_number`: int
  - `memory_type`: str ('conversation', 'observation', 'murder', 'vote')
  - `summary`: str (LLM-generated summary)
  - `participants`: List[str] (agent IDs involved)
  - `emotional_valence`: float (-1.0 to 1.0)
  - `suspicion_delta`: float (change in suspicion levels)
  - `embedding`: List[float] (512-dim vector)

#### 2.2 Implement EpisodicMemoryManager - DONE
- **File**: `src/agents/episodic_memory_manager.py` (new)
- **Methods**:
  - `store_memory(memory: EpisodicMemory)`: Store with embedding
  - `retrieve_relevant(agent_id: str, query: str, day_range: tuple, top_k: int)`: Vector search + metadata filter
  - `get_memories_by_day(agent_id: str, day: int)`: Get all memories from specific day
  - `get_memories_by_type(agent_id: str, memory_type: str)`: Filter by type
  - `delete_agent_memories(agent_id: str)`: Cleanup on agent deletion

### 3. Semantic Memory System - DONE

#### 3.1 Create SemanticMemory Model - DONE
- **File**: `src/models/memory.py` (extend)
- **Fields**:
  - `agent_id`: str
  - `core_beliefs`: Dict[str, Any]
    - `trustworthiness`: Dict[agent_id, float]
    - `role_suspicions`: Dict[agent_id, Dict]
  - `personality_drift`: Dict[str, List[Dict]]
    - Axis name → list of {day, value, trigger}
  - `strategic_insights`: List[str]
  - `last_updated`: int (day number)

#### 3.2 Implement SemanticMemoryManager - DONE
- **File**: `src/agents/semantic_memory_manager.py` (new)
- **Storage**: JSON files per agent (`data/semantic_memory/{agent_id}.json`)
- **Methods**:
  - `load_semantic_memory(agent_id: str)`: Load from JSON
  - `save_semantic_memory(semantic: SemanticMemory)`: Save to JSON
  - `update_beliefs(agent_id: str, new_beliefs: Dict)`: Update core beliefs
  - `record_personality_drift(agent_id: str, axis: str, value: float, trigger: str, day: int)`: Track drift
  - `add_strategic_insight(agent_id: str, insight: str)`: Add learned pattern
  - `get_belief_about(agent_id: str, target_id: str)`: Get trust level for specific agent

### 4. Sleep Consolidation System - DONE

#### 4.1 Create SleepConsolidationManager - DONE
- **File**: `src/agents/sleep_consolidation_manager.py` (new)
- **Process**:
  1. Extract salient events from STM using LLM
  2. Generate episodic summaries through agent's personality lens
  3. Create embeddings for each summary
  4. Store in SQLite with metadata
  5. If day % 2 == 0, run Reflect-Evolve to update semantic memory
  6. Clear STM
- **Methods**:
  - `consolidate_sleep(agent: Agent, day: int, session: Session)`: Full consolidation pipeline
  - `extract_salient_events(stm: List[Dict], persona: Persona) -> List[Dict]`: LLM extraction
  - `summarize_event(event: Dict, persona: Persona) -> str`: Personality-aware summary
  - `reflect_evolve(agent: Agent, recent_episodes: List[EpisodicMemory]) -> SemanticMemory`: Update beliefs

#### 4.2 Design "Reflect-Evolve" Prompt - DONE
- **File**: `src/llm/prompts.py` (extend)
- **Purpose**: Update core beliefs based on recent experiences
- **Components**:
  - Current semantic memory (beliefs, drift, insights)
  - Recent episodic memories (last 3 days)
  - Agent's personality traits
  - Instructions to synthesize and evolve beliefs
  - Output format for updated semantic memory

### 5. New Conversation Types

#### 5.1 Extend ConversationType Enum
- **File**: `src/models/conversation.py`
- **Add**: `TOWER = "tower"`, `BREAKFAST = "breakfast"`

#### 5.2 Implement Tower Conversation
- **File**: `src/conversation/orchestrator.py` (extend)
- **Method**: `run_tower_conversation(agents: List[Agent], conversation: Conversation, ...)`
- **Features**:
  - Only traitors participate
  - System prompt: "You are in the Tower with your fellow traitors. Discuss your deception strategies and decide who to murder tonight."
  - Memory impact: Only traitors' STM updated
  - Output: Murder target selection

#### 5.3 Implement Breakfast Conversation
- **File**: `src/conversation/orchestrator.py` (extend)
- **Method**: `run_breakfast_conversation(agents: List[Agent], victim: str, ...)`
- **Features**:
  - All alive agents participate
  - System prompt: "You are at breakfast. {victim} was found murdered last night. React to this news."
  - Memory impact: All agents' STM updated
  - Sequential reactions (not round-robin)

### 6. Voting System

#### 6.1 Create Vote Model
- **File**: `src/models/vote.py` (new)
- **Fields**:
  - `vote_id`: str
  - `day_number`: int
  - `voter_id`: str
  - `target_id`: str
  - `reasoning`: str (LLM-generated explanation)
  - `timestamp`: datetime

#### 6.2 Implement VotingSystem
- **File**: `src/conversation/voting_system.py` (new)
- **Methods**:
  - `collect_private_ballots(agents: List[Agent], day: int) -> List[Vote]`: 1-on-1 prompts to lock in votes
  - `reveal_votes(votes: List[Vote]) -> Dict[str, int]`: Round-robin reveal
  - `tally_votes(votes: List[Vote]) -> str`: Determine banishment target
  - `execute_banishment(session: Session, target_id: str)`: Update agent status

#### 6.3 Design Voting Prompt
- **File**: `src/llm/prompts.py` (extend)
- **Components**:
  - Current game state
  - Recent memories (STM + relevant episodic)
  - Beliefs about other agents (semantic memory)
  - Instructions: "Who do you vote to banish? Provide your reasoning."
  - Output format: target_id + reasoning

### 7. Context Awareness & Filtering

#### 7.1 Add Location Context to Prompts
- **File**: `src/llm/prompts.py` (extend)
- **Update**: `build_agent_prompt()` function
- **Add**:
  - `location`: str (e.g., "Tower", "Breakfast", "Private Conversation")
  - `participants`: List[str] (who's actually in the room)
  - Context-aware instructions based on location

#### 7.2 Implement Participant Filtering
- **File**: `src/agents/memory_manager.py` (extend)
- **Method**: `filter_memories_by_context(stm: List[Dict], conversation_type: str, participants: List[str])`
- **Logic**:
  - Tower conversations: Only show memories from other traitors
  - Breakfast: Show all memories, but mark murder victim
  - Private: Only show memories involving current participants

#### 7.3 Filter Dead Agents
- **File**: `src/conversation/orchestrator.py` (extend)
- **Update**: All conversation methods
- **Logic**: Filter `agent.is_alive == True` before any agent participation
- **Memory**: Dead agents' memories still accessible but they don't generate new responses

### 8. UI Enhancements

#### 8.1 Add Phase Control Buttons
- **File**: `templates/session.html`
- **Add**:
  - "End Day" button → triggers sleep consolidation
  - "Tower" button → opens Tower conversation UI
  - "Breakfast" button → opens Breakfast conversation UI
  - "Vote" button → starts voting process

#### 8.2 Create Memory Inspection UI
- **File**: `templates/partials/memory_inspector.html` (new)
- **Features**:
  - Tabs: STM | Episodic | Semantic
  - STM: Recent messages (current implementation)
  - Episodic: Searchable memory timeline with filters
  - Semantic: Beliefs graph, personality drift chart, strategic insights

#### 8.3 Update Conversation UI
- **File**: `templates/conversation.html`
- **Add**:
  - Location indicator (Tower/Breakfast/etc.)
  - Participant list with status badges
  - Memory context panel showing relevant memories

### 9. API Endpoints

#### 9.1 Sleep Consolidation
- **File**: `src/api/routes.py` (extend)
- **Endpoint**: `POST /api/sessions/{session_id}/end-day`
- **Action**: Trigger sleep consolidation for all alive agents
- **Response**: Summary of consolidated memories

#### 9.2 Tower Phase
- **Endpoint**: `POST /api/sessions/{session_id}/tower`
- **Action**: Start Tower conversation with traitors
- **Response**: Conversation ID + redirect

#### 9.3 Breakfast Phase
- **Endpoint**: `POST /api/sessions/{session_id}/breakfast`
- **Action**: Start Breakfast conversation with murder reveal
- **Request**: `victim_id` (from Tower phase)
- **Response**: Conversation ID + redirect

#### 9.4 Voting Phase
- **Endpoint**: `POST /api/sessions/{session_id}/vote`
- **Action**: Start voting process
- **Response**: Voting results + banishment

#### 9.5 Memory Inspection
- **Endpoint**: `GET /api/agents/{agent_id}/episodic-memory`
- **Response**: Episodic memories with filters
- **Endpoint**: `GET /api/agents/{agent_id}/semantic-memory`
- **Response**: Semantic memory (beliefs, drift, insights)

### 10. Session State Management

#### 10.1 Update GameState Model
- **File**: `src/models/session.py` (extend)
- **Add**:
  - `murdered_this_night`: Optional[str]
  - `banished_yesterday`: Optional[Dict[str, Any]]
  - `last_consolidation_day`: int (track when semantic memory was updated)

#### 10.2 Phase Transition Logic
- **File**: `src/api/routes.py` (extend)
- **Validate**:
  - Tower: At least 2 traitors alive
  - Breakfast: Murder victim set
  - Vote: All agents alive have participated in round table
  - Sleep: Day has progressed through all phases

## Testing Strategy

### Unit Tests
- EmbeddingClient: Test embedding generation and token counting
- EpisodicMemoryManager: Test storage, retrieval, vector search
- SemanticMemoryManager: Test belief updates, drift tracking
- SleepConsolidationManager: Test consolidation pipeline
- VotingSystem: Test ballot collection, tallying, banishment

### Integration Tests
- Full day cycle: Setup → Breakout → Tower → Breakfast → Vote → Sleep
- Memory consolidation: STM → EM → SM flow
- Context awareness: Verify agents know location and participants
- Dead agent filtering: Ensure dead agents don't participate

### End-to-End Tests
- Multi-day simulation: Run 3 days with all phases
- Traitor coordination: Verify traitors can coordinate in Tower
- Faithful detection: Verify faithful agents can detect traitors
- Memory evolution: Verify semantic memory updates every 2 days

## Implementation Order

### Week 1: Memory Infrastructure
1. Add sqlite-vec dependency + test installation
2. Create SQLite schema + test schema creation
3. Implement EmbeddingClient + test embedding generation
4. Create EpisodicMemory model + test model validation
5. Implement EpisodicMemoryManager + test CRUD operations
6. Create SemanticMemory model + test model validation
7. Implement SemanticMemoryManager + test CRUD operations
8. Design Reflect-Evolve prompt

### Week 2: Sleep Consolidation
9. Create SleepConsolidationManager + test initialization
10. Implement STM→EM consolidation + test consolidation pipeline
11. Implement Reflect-Evolve for semantic memory + test belief updates
12. Add "End Day" API endpoint + test endpoint
13. Add "End Day" button to UI
14. Test sleep consolidation end-to-end

### Week 3: New Conversation Types
15. Add TOWER/BREAKFAST to ConversationType + test enum values
16. Implement Tower conversation orchestration + test traitor filtering
17. Implement Breakfast conversation orchestration + test murder reveal
18. Add Tower/Breakfast API endpoints + test endpoints
19. Add Tower/Breakfast buttons to UI
20. Test Tower and Breakfast phases end-to-end

### Week 4: Voting & Context Awareness
21. Create Vote model + test model validation
22. Implement VotingSystem + test ballot collection and tallying
23. Design voting prompt + test prompt generation
24. Add voting API endpoint + test endpoint
25. Add Vote button to UI
26. Add location context to prompts + test prompt construction
27. Implement participant filtering + test filtering logic
28. Filter dead agents from conversations + test dead agent exclusion
29. Test voting system end-to-end
30. Test context awareness in all conversation types

### Week 5: Memory Inspection & Polish
31. Create memory inspection UI + test UI components
32. Add episodic/semantic memory API endpoints + test endpoints
33. Update session state management + test state transitions
34. Add murder selection in Tower + test murder logic
35. Update agent status after murder/banishment + test status updates
36. Test full day cycle end-to-end
37. Test multi-day simulation (3+ days)
38. Documentation and cleanup

## Success Criteria

- ✅ Agents can consolidate STM to episodic memory with embeddings
- ✅ Agents can retrieve relevant episodic memories via vector search
- ✅ Semantic memory updates every 2 days with personality evolution
- ✅ Tower conversations work with traitors only
- ✅ Breakfast reveals murder victim to all agents
- ✅ Voting system collects private ballots and reveals results
- ✅ Dead agents never participate in conversations
- ✅ Agents know their location and who's in the room
- ✅ Memory inspection UI shows all three memory tiers
- ✅ Full day cycle works end-to-end

## Open Questions

1. **Embedding Cost**: qwen3-embedding-8b pricing via OpenRouter? Need to verify.
2. **Vector Search Performance**: sqlite-vec performance with 512-dim vectors? May need indexing.
3. **Memory Retention**: Should episodic memories decay over time? Not in Phase 2.
4. **Personality Drift Limits**: How much can beliefs change in one Reflect-Evolve? Need guardrails.
5. **Murder Selection**: How do traitors decide who to murder? Tower conversation or separate prompt?
6. **Vote Tie-Breaking**: What happens on vote ties? Random or re-vote?

## Dependencies

### New Python Packages
- `sqlite-vec`: Vector similarity search in SQLite

### Existing Packages (No Changes)
- `fastapi`, `uvicorn`, `jinja2`, `httpx`, `python-dotenv`, `pydantic`, `python-multipart`

### External Services
- OpenRouter API (existing)
  - Model: `qwen/qwen3-embedding-8b` (new)
  - Model: `mistralai/mistral-small-creative` (existing)

## Migration Notes

### No Database Migrations Needed
- SQLite is new for Phase 2, so no migration from Phase 1 JSON storage
- JSON files remain for STM, logs, and semantic memory
- SQLite only for episodic memory with embeddings

### Backward Compatibility
- Phase 1 sessions can continue using STM only
- Phase 2 features only available for new sessions
- Can optionally upgrade Phase 1 sessions by running sleep consolidation

## Risks & Mitigations

### Risk 1: Embedding API Cost
- **Mitigation**: Use cheap model, cache embeddings, batch requests
- **Fallback**: Local embedding model if OpenRouter too expensive

### Risk 2: Vector Search Performance
- **Mitigation**: Limit retrieval to top-k=5, use day range filters
- **Fallback**: Simple keyword search if vector search too slow

### Risk 3: Memory Consolidation Quality
- **Mitigation**: Careful prompt engineering, human evaluation of summaries
- **Fallback**: Manual review and adjustment of consolidated memories

### Risk 4: Agent Hallucination
- **Mitigation**: Strict participant filtering, explicit location context
- **Fallback**: Add validation rules to catch obvious hallucinations

## Next Steps

1. Review and approve this plan
2. Set up development environment with sqlite-vec
3. Begin Week 1 implementation (memory infrastructure)
4. Weekly progress reviews and plan adjustments
5. Final testing and documentation
