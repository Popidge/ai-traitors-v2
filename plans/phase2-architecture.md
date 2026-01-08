# Phase 2 Architecture Overview

## System Architecture

```mermaid
graph TB
    subgraph "User Interface"
        UI[Web Dashboard<br/>HTMX + Tailwind]
    end
    
    subgraph "API Layer"
        API[FastAPI Routes]
    end
    
    subgraph "Business Logic"
        CO[Conversation Orchestrator]
        VM[Voting System]
        SM[Sleep Consolidation Manager]
    end
    
    subgraph "Memory System"
        MM[Memory Manager<br/>STM - JSON]
        EM[Episodic Memory Manager<br/>SQLite + Embeddings]
        SEM[Semantic Memory Manager<br/>JSON - Beliefs]
    end
    
    subgraph "LLM Integration"
        ORC[OpenRouter Client<br/>Chat]
        ORE[OpenRouter Client<br/>Embeddings]
    end
    
    subgraph "Storage"
        JSON[JSON Files<br/>Sessions, Agents, STM, Logs]
        SQL[SQLite DB<br/>Episodic + Vectors]
    end
    
    UI --> API
    API --> CO
    API --> VM
    API --> SM
    API --> MM
    API --> EM
    API --> SEM
    
    CO --> MM
    CO --> EM
    CO --> SEM
    VM --> MM
    VM --> EM
    VM --> SEM
    SM --> MM
    SM --> EM
    SM --> SEM
    
    CO --> ORC
    VM --> ORC
    SM --> ORC
    EM --> ORE
    
    MM --> JSON
    EM --> SQL
    SEM --> JSON
```

## Data Flow: Sleep Consolidation

```mermaid
sequenceDiagram
    participant User
    participant API
    participant SCM
    participant MM
    participant EM
    participant SEM
    participant LLM
    participant ORE
    
    User->>API: Click "End Day"
    API->>SCM: consolidate_sleep(agents, day)
    
    loop For each agent
        SCM->>MM: get_stm(agent)
        SCM->>LLM: extract_salient_events(stm, persona)
        LLM-->>SCM: events
        
        loop For each event
            SCM->>LLM: summarize_event(event, persona)
            LLM-->>SCM: summary
            SCM->>ORE: embed(summary)
            ORE-->>SCM: embedding
            SCM->>EM: store_memory(summary, embedding)
        end
        
        alt Day is even (every 2 days)
            SCM->>EM: retrieve_recent_episodes(agent, 3)
            SCM->>SEM: load_semantic_memory(agent)
            SCM->>LLM: reflect_evolve(episodes, semantic)
            LLM-->>SCM: updated_beliefs
            SCM->>SEM: update_beliefs(agent, updated_beliefs)
        end
        
        SCM->>MM: clear_stm(agent)
    end
    
    SCM-->>API: Consolidation complete
    API-->>User: Success message
```

## Data Flow: Tower Phase

```mermaid
sequenceDiagram
    participant User
    participant API
    participant CO
    participant MM
    participant EM
    participant SEM
    participant LLM
    
    User->>API: Click "Tower"
    API->>CO: get_traitors(session)
    CO->>MM: filter_agents_by_role(traitor)
    
    loop Traitor conversation rounds
        CO->>EM: retrieve_relevant_memories(traitor, query)
        CO->>SEM: load_semantic_memory(traitor)
        CO->>LLM: generate_response(context, persona, location="Tower")
        LLM-->>CO: response
        CO->>MM: add_to_stm(traitor, response)
    end
    
    CO->>LLM: decide_murder_target(traitors, conversation)
    LLM-->>CO: victim_id
    CO->>MM: store_murder_decision(traitors, victim)
    
    CO-->>API: victim_id
    API-->>User: Murder target selected
```

## Data Flow: Voting Phase

```mermaid
sequenceDiagram
    participant User
    participant API
    participant VM
    participant MM
    participant EM
    participant SEM
    participant LLM
    
    User->>API: Click "Vote"
    API->>VM: start_voting(session, day)
    
    loop For each alive agent
        VM->>MM: get_stm(agent)
        VM->>EM: retrieve_relevant_memories(agent, "voting")
        VM->>SEM: load_beliefs_about_others(agent)
        VM->>LLM: collect_private_ballot(context, beliefs)
        LLM-->>VM: target_id + reasoning
        VM->>MM: store_vote(agent, target, reasoning)
    end
    
    VM->>VM: tally_votes(all_votes)
    VM->>VM: reveal_votes(round_robin)
    
    alt Vote majority exists
        VM->>API: banish(target_id)
        API->>MM: update_agent_status(target_id, dead)
    else Vote tie
        VM->>API: tie_breaker()
    end
    
    VM-->>API: Voting complete
    API-->>User: Results displayed
```

## Memory Retrieval Flow

```mermaid
graph LR
    A[Agent needs context] --> B{What type?}
    
    B -->|Recent| C[STM<br/>Last 5 messages]
    B -->|Relevant past| D[Episodic Memory<br/>Vector search + filters]
    B -->|Beliefs| E[Semantic Memory<br/>Trust levels, suspicions]
    
    C --> F[Format for prompt]
    D --> F
    E --> F
    
    F --> G[Build agent prompt]
    G --> H[Send to LLM]
    
    subgraph "Filters Applied"
        D --> D1[Day range]
        D --> D2[Participants]
        D --> D3[Memory type]
        D --> D4[Emotional valence]
    end
```

## Conversation Type Matrix

| Conversation Type | Participants | Memory Impact | Location | Special Rules |
|-----------------|--------------|---------------|----------|--------------|
| Agent-Agent | 2 agents (private) | Both agents' STM | Private room | No one else knows |
| Round Table | All alive agents | All agents' STM | Round table | Broadcast to all |
| Tower | Traitors only | Traitors' STM only | Tower | Faithful don't know |
| Breakfast | All alive agents | All agents' STM | Breakfast | Murder revealed |
| User-Agent | User + 1 agent | NO memory impact | Producer interview | For observation only |

## Game Phase Flow

```mermaid
stateDiagram-v2
    [*] --> Setup: Create session
    Setup --> Breakout: Add agents & assign roles
    
    Breakout --> Tower: Night falls
    Tower --> Breakfast: Murder committed
    Breakfast --> Vote: Discuss at round table
    Vote --> Sleep: Banishment complete
    Sleep --> Breakout: New day begins
    
    state Tower {
        [*] --> TraitorsMeet
        TraitorsMeet --> DiscussStrategy
        DiscussStrategy --> SelectVictim
        SelectVictim --> [*]
    }
    
    state Breakfast {
        [*] --> RevealMurder
        RevealMurder --> AgentReactions
        AgentReactions --> [*]
    }
    
    state Vote {
        [*] --> CollectBallots
        CollectBallots --> RevealVotes
        RevealVotes --> TallyVotes
        TallyVotes --> ExecuteBanishment
        ExecuteBanishment --> [*]
    }
    
    state Sleep {
        [*] --> ConsolidateSTM
        ConsolidateSTM --> GenerateEmbeddings
        GenerateEmbeddings --> StoreEpisodic
        StoreEpisodic --> ReflectEvolve
        ReflectEvolve --> UpdateSemantic
        UpdateSemantic --> ClearSTM
        ClearSTM --> [*]
    }
```

## Memory Tier Characteristics

| Tier | Storage | Scope | Retention | Retrieval Method |
|------|---------|-------|-----------|-----------------|
| STM | JSON (in-memory) | Current day only | Cleared after sleep | Recent messages (last 5) |
| Episodic | SQLite + embeddings | All past events | Permanent | Vector search + metadata filters |
| Semantic | JSON | Beliefs & personality | Permanent | Direct access + evolution |

## Key Design Decisions Rationale

### 1. Why sqlite-vec instead of separate vector DB?
- **No migrations needed**: Fresh start for Phase 2
- **Single dependency**: No additional services to manage
- **Local-first**: No external API calls for retrieval
- **Sufficient performance**: For our use case (hundreds of memories per agent)

### 2. Why JSON for semantic memory?
- **Human-readable**: Easy to inspect and debug
- **Flexible schema**: Beliefs can evolve without migrations
- **Git-friendly**: Can track changes over time
- **Simple backup**: Just copy files

### 3. Why 512-dim embeddings?
- **Balance**: Good enough for semantic similarity without excessive storage
- **Cost-effective**: Lower dimension = cheaper API calls
- **Performance**: Faster vector search with smaller vectors
- **Model support**: qwen3-embedding-8b supports this dimension

### 4. Why "Reflect-Evolve" every 2 days?
- **Stability**: Prevents rapid personality swings
- **Data accumulation**: Gives agent enough experiences to learn from
- **Cost efficiency**: Reduces LLM API calls
- **Observability**: Easier to track evolution with distinct checkpoints

### 5. Why private ballots for voting?
- **Authenticity**: Matches real game mechanics
- **Strategic depth**: Agents can't see others' votes before deciding
- **Drama**: Reveal phase creates tension
- **Memory impact**: Agents remember who voted for whom

### 6. Why Tower conversations are secret?
- **Game mechanics**: Faithful shouldn't know traitor strategies
- **Memory integrity**: Prevents information leakage
- **Narrative**: Creates mystery and suspense
- **Testing**: Can evaluate if traitors maintain cover

## Technology Stack Summary

### Backend
- **Framework**: FastAPI (async Python)
- **Storage**: 
  - JSON: Sessions, agents, STM, logs, semantic memory
  - SQLite: Episodic memory with vector embeddings
- **LLM**: OpenRouter API
  - Chat: mistralai/mistral-small-creative
  - Embeddings: qwen/qwen3-embedding-8b (512 dims)

### Frontend
- **Framework**: HTMX + Tailwind CSS
- **Real-time**: Server-sent events for streaming
- **State**: Managed via HTMX attributes

### Dependencies
```toml
[dependencies]
fastapi = ">=0.115.0"
uvicorn = ">=0.32.0"
jinja2 = ">=3.1.0"
httpx = ">=0.27.0"
python-dotenv = ">=1.0.0"
pydantic = ">=2.9.0"
python-multipart = ">=0.0.21"
sqlite-vec = ">=0.1.0"  # NEW for Phase 2
```

## File Structure Changes

### New Files
```
src/
├── storage/
│   └── sqlite_store.py              # SQLite + vector operations
├── llm/
│   └── embedding_client.py          # OpenRouter embeddings
├── agents/
│   ├── episodic_memory_manager.py   # Episodic memory CRUD
│   ├── semantic_memory_manager.py   # Semantic memory CRUD
│   └── sleep_consolidation_manager.py  # STM→EM→SM pipeline
├── conversation/
│   └── voting_system.py            # Voting logic
└── models/
    └── vote.py                     # Vote model

templates/
└── partials/
    └── memory_inspector.html        # Three-tier memory UI
```

### Modified Files
```
src/
├── models/
│   ├── memory.py                    # Add EpisodicMemory, SemanticMemory
│   ├── conversation.py             # Add TOWER, BREAKFAST types
│   └── session.py                  # Add murder/banishment tracking
├── llm/
│   └── prompts.py                  # Add location, participant context
├── agents/
│   └── memory_manager.py            # Add context filtering
├── conversation/
│   └── orchestrator.py             # Add Tower, Breakfast methods
└── api/
    └── routes.py                    # Add Phase 2 endpoints

templates/
├── session.html                    # Add phase control buttons
└── conversation.html               # Add location/participant info

pyproject.toml                      # Add sqlite-vec dependency
```

### New Data Directories
```
data/
├── sessions/                       # Existing
├── agents/                         # Existing
├── conversations/                  # Existing
├── memories/                       # Existing (STM only)
├── semantic_memory/                 # NEW: Semantic memory JSONs
└── episodic_memory.db              # NEW: SQLite with vectors
```

## Success Metrics

### Functional
- ✅ All agents can complete sleep consolidation in < 30 seconds
- ✅ Vector search returns relevant memories in < 100ms
- ✅ Tower conversations complete without errors
- ✅ Breakfast reveals murder to all agents
- ✅ Voting system handles ties correctly
- ✅ Dead agents never participate in conversations

### Quality
- ✅ Episodic summaries capture key events
- ✅ Semantic memory evolves believably
- ✅ Agents maintain personality across days
- ✅ Context awareness prevents hallucinations
- ✅ Memory retrieval is accurate and relevant

### Performance
- ✅ API response time < 500ms for all endpoints
- ✅ Embedding generation < 1 second per text
- ✅ Sleep consolidation < 2 minutes for 8 agents
- ✅ Memory inspection UI loads in < 1 second

### Observability
- ✅ All LLM calls logged with prompts and responses
- ✅ Memory transformations visible in UI
- ✅ Token usage tracked per agent
- ✅ Errors reported with context
