# AI Traitors - an experiment in multi-agent AI, memory and language

## Initial Design doc

## Aim
A web app where multiple AI agents with different personalities play the game "The Traitors", inspired by the hit BBC TV show. The user acts as the "producer/host", directing the general flow of the game, deciding what conversations take place and when, and talking to the contestants to see who they'd like to talk to, or what they're thinking.

## Tech
Scripting - Python (via uv) to handle general logic and LLM calls.
LLM - Openrouter API, using cheap/free models, user defineable at game setup. To start, we'll use mistralai/mistral-small-creative via openrouter - cheap ($0.10/Mtok input, $0.30/Mtok output) and fast (190+ tok/sec through API) as well as tailored for this kind of roleplaying. 32,768 token context window.
Database - Something small, local and schemaless - we're only using it for storage and retrieval of conversations with/between LLM agents
Frontend - Simple HTML (or HTMX for a little more interactivity). Observability is important - we should have responsive updates indicating LLM call progress, and a way to see the full conversation logs as a MVP feature.

## The players
Each player is a separate instance of an AI model. Thier "persona" is controlled by thier system prompt and contains the following:
    - Name
    - Occupation
    - age
    - Traitor/Faithful(/null at start of game)
    - Long term memory (see dedicated section)

The player's short term memory forms part of the message prompt - it contains transcripts of all of the conversations had that they were involved in on that specific day, the current game state, and the situation, prompting thier reply at that particular stage of the game.

## Long term memory
    - Before a new game day, players "sleep" - this is where the short term memories of the day are summarised and added to thier system prompt. This could be lossy, or it could allow new syntheses of information - part of the fun! 
    - To action this process, we simply send a message with the current system prompt, the entire day's "short term memory", and ask the agent to summarise the day's events, alongside their long-term memory to create a slightly larger, new long-term memory segment to go into the next day. In future, we can add controls to experiment with this - limits on how much they can add to long-term memory, models and biases based on personality that affect quality and quantity of info moved to long-term memory, and weighting towards recency of memory. For now, we'll keep it fairly generic.

## Key philosophies
    - We're using system prompts and conversation logs as memories to enrich LLMs to roleplay - really important this is robust and well-kept. 
    - As a game of social interaction, conversation between players is key. Regardless of group size, conversations go round-robin within the group for as long as the user wishes.
    - This is an experiment in multi-agent systems communicating and forming memories - we should reserve scope to make changes and see how we can tweak the memory-forming process, prompting strategies and personality directives to see what results we get.

---------

# **AI Traitors: Comprehensive Technical Specification**

## **Core Philosophy & Design Principles**

1. **Memory is a first-class citizen** - Not an afterthought bolted onto prompts. The entire system is built around persistent, evolvable agent memory.
2. **Flexibility over prescription** - Game flow is user-managed; the system provides rails, not rails. You can run any conversation topology you like.
3. **Observability by default** - Every memory transformation, personality drift, and conversation decision is logged and inspectable in real-time.
4. **Cost-conscious** - Designed for cheap/free OpenRouter models; token usage is minimized through aggressive summarization and retrieval.
5. **Local-first, reproducible** - All state is in SQLite/JSON; no cloud dependencies. Wipe and replay from logs.

---

## **1. Agent Architecture & Memory System**

### **1.1 Agent Persona Model**

Each agent is defined by a **Persona Manifest** (JSON file):

```json
{
  "agent_id": "uuid-v4",
  "name": "Dr. Helena Vance",
  "demographics": {
    "age": 42,
    "occupation": "Forensic Psychologist",
    "background": "Ex-MI6 profiler, specialises in deception detection"
  },
  "personality_traits": {
    "openness": 0.8,
    "conscientiousness": 0.9,
    "extraversion": 0.6,
    "agreeableness": 0.4,
    "neuroticism": 0.3,
    "custom_axes": {
      "suspicion": 0.7,
      "loyalty": 0.5
    }
  },
  "communication_style": {
    "tone": "analytical, clipped, uses technical jargon",
    "tendencies": ["asks probing questions", "rarely volunteers information", "notices micro-expressions"],
    "speech_patterns": ["frequent use of \"interesting...\"", "pauses before answering"]
  },
  "initial_beliefs": {
    "trust_in_group": 0.5,
    "desire_to_be_traitor": 0.2,
    "risk_tolerance": 0.6
  },
  "model_config": {
    "provider": "openrouter",
    "model": "anthropic/claude-3-haiku",
    "temperature": 0.7,
    "max_tokens": 512
  }
}
```

**Persona Generation Modes:**
- **Manual**: You write the JSON
- **LLM-Assisted**: Provide a seed (e.g., "grumpy Scottish gamekeeper"), system generates full manifest using a cheap model
- **Random**: System samples from trait distributions, ensures diversity

### **1.2 Three-Tier Memory Architecture**

#### **Tier 1: Short-Term Memory (STM) - "Working Context"**
- **Scope**: Current game day only
- **Storage**: In-memory Python dict, persisted to SQLite at end of day
- **Content**: 
  - Raw conversation transcripts (speaker, timestamp, message)
  - Current game state (who's alive, who's traitor, recent murders)
  - Unresolved suspicions and immediate emotional reactions
- **Retention**: Cleared after "sleep" consolidation
- **Token budget**: ~2k tokens (configurable)

#### **Tier 2: Episodic Memory (EM) - "What Happened"**
- **Scope**: Consolidated daily events, stored permanently
- **Storage**: SQLite table `episodic_memories` with vector embeddings
- **Schema**:
  ```sql
  CREATE TABLE episodic_memories (
    memory_id TEXT PRIMARY KEY,
    agent_id TEXT,
    day_number INTEGER,
    memory_type TEXT, -- 'conversation', 'observation', 'murder', 'vote'
    summary TEXT, -- LLM-generated summary of the event
    participants TEXT[], -- Array of agent IDs involved
    emotional_valence REAL, -- -1.0 to 1.0
    suspicion_delta REAL, -- Change in suspicion levels
    embedding BLOB -- 768-dim vector for retrieval
  );
  ```
- **Formation**: Generated during "sleep" phase via **Prospective Reflection** prompt
- **Retrieval**: Dense vector search + metadata filtering (day range, participants)

#### **Tier 3: Semantic Memory (SM) - "What It Means"**
- **Scope**: Persistent beliefs, personality drift, learned patterns
- **Storage**: JSON file per agent (`/agents/{agent_id}/semantic_memory.json`)
- **Content**:
  ```json
  {
    "core_beliefs": {
      "trustworthiness": {
        "agent_123": 0.3,
        "agent_456": 0.8
      },
      "role_suspicions": {
        "agent_123": {"traitor_probability": 0.7, "evidence": ["voted late", "defended murderer"]}
      }
    },
    "personality_drift": {
      "suspicion_axis": [
        {"day": 1, "value": 0.5, "trigger": "initial state"},
        {"day": 3, "value": 0.8, "trigger": "witnessed murder of ally"}
      ]
    },
    "strategic_insights": [
      "Players who talk early in round table are often faithful",
      "Dr. Vance becomes defensive when accused"
    ]
  }
  ```
- **Formation**: Updated via **Reflect-Evolve** engine every 2-3 days (configurable)
- **Traceability**: Full git-style history in `semantic_memory_history.jsonl`

### **1.3 Memory Operations**

#### **Sleep Consolidation (End of Day)**
```python
# Pseudocode
def consolidate_sleep(agent_id, day_transcript):
    # 1. Extract salient events
    events = llm_extract_events(
        system_prompt="Extract all significant social interactions, accusations, and emotional reactions",
        transcript=day_transcript
    )
    
    # 2. Generate episodic summaries
    for event in events:
        summary = llm_summarize_event(
            event=event,
            style=agent.communication_style
        )
        embedding = generate_embedding(summary)
        store_episodic_memory(agent_id, summary, embedding, metadata)
    
    # 3. Update semantic beliefs
    if day_number % 2 == 0:  # Every other day
        new_beliefs = llm_reflect_evolve(
            recent_episodes=get_last_n_episodes(agent_id, n=3),
            current_semantic=load_semantic_memory(agent_id)
        )
        update_semantic_memory(agent_id, new_beliefs)
    
    # 4. Clear STM
    clear_short_term_memory(agent_id)
```

#### **Retrieval (During Conversation)**
```python
def retrieve_relevant_memories(agent_id, query_context):
    # 1. Get recent STM (last 5 messages)
    recent_stm = get_recent_stm(agent_id, k=5)
    
    # 2. Query episodic memory
    relevant_episodes = vector_search(
        query=query_context,
        filter={"agent_id": agent_id, "day_range": [current_day-3, current_day-1]},
        top_k=5
    )
    
    # 3. Get semantic beliefs about participants
    semantic = load_semantic_memory(agent_id)
    participant_beliefs = {
        pid: semantic.core_beliefs.trustworthiness.get(pid, 0.5)
        for pid in query_context.participants
    }
    
    # 4. Rank and format
    return format_memories_for_prompt(
        stm=recent_stm,
        episodes=relevant_episodes,
        beliefs=participant_beliefs,
        token_budget=1500
    )
```

**Retrieval Strategies (Configurable):**
- **Recency-weighted**: More recent episodes boosted by factor `e^(-λ * days_ago)`
- **Emotionally salient**: Events with |valence| > 0.7 get priority
- **Suspicion-driven**: Episodes involving high-suspicion targets prioritized
- **Random sampling**: 10% of retrieval is random (prevents echo chambers)

---

## **2. Conversation Orchestration System**

### **2.1 Conversation Types**

#### **Type A: User-Agent 1-on-1**
- **Memory impact**: **NONE** - These are "producer interviews" for your benefit only
- **Log location**: `/sessions/{session_id}/producer_chats/{agent_id}.jsonl`
- **Use case**: "Dr. Vance, why did you vote for Marcus yesterday?"

#### **Type B: Agent-Agent Private**
- **Memory impact**: Full STM + EM storage for both agents
- **Topology**: Any subgraph of alive agents
- **Moderation**: Optional "facilitator" prompt to keep conversations on-track
- **Log location**: `/sessions/{session_id}/conversations/{conv_id}.jsonl`

#### **Type C: Round Table (Broadcast)**
- **Memory impact**: All agents hear all messages; stored in each STM
- **Turn management**: Strict round-robin; user can skip/pass agents
- **Interruption**: User can inject questions mid-round
- **Log location**: `/sessions/{session_id}/round_tables/{day}_{round}.jsonl`

#### **Type D: Tower (Traitors Only)**
- **Memory impact**: Only traitors participate; stored in their STM + EM
- **Secrecy**: Faithful agents' memories are **not** updated (they don't know it happened)
- **Special rules**: Traitors can see each other's identity in system prompt

### **2.2 Conversation Lifecycle**

```python
# Every conversation follows this state machine:
CREATED → ACTIVE → PAUSED → RESUMED → FINALIZED → ARCHIVED

# ACTIVE phase:
while not user_ends_conversation:
    for agent in turn_order:
        # 1. Retrieve memories
        context = retrieve_relevant_memories(agent.id, conversation_context)
        
        # 2. Generate response
        response = llm_generate(
            system_prompt=build_agent_prompt(agent, context),
            conversation_history=get_stm(agent.id),
            instruction="Respond naturally, reveal nothing about your role unless strategically useful"
        )
        
        # 3. Update STM
        append_to_stm(agent.id, response)
        
        # 4. Stream to UI
        yield response
        
        # 5. User can interrupt here
        if user_injection:
            handle_user_injection()
```

**Key Features:**
- **Turn timeout**: 30s per agent (configurable); auto-pass if LLM hangs
- **Token guardrails**: Hard limit at 90% of model's context; auto-summarize if exceeded
- **Backchannel**: User can send "/whisper agent_id message" to nudge without full injection
- **Pause/Resume**: Full state saved; can resume days later

### **2.3 Prompt Engineering Strategy**

**Base System Prompt Template:**
```
You are {name}, a {age}-year-old {occupation}. {background}

Your personality: {personality_traits}
You speak like this: {communication_style}

CURRENT GAME STATE:
Day: {day}
Status: {'Traitor' if is_traitor else 'Faithful'}
Alive players: {list_of_alive_agents}
Murdered tonight: {victim_or_none}

YOUR MEMORIES:
{retrieved_memories}

INSTRUCTIONS:
- Stay in character at all times
- If you're a traitor, protect your secret but subtly manipulate others
- If you're faithful, detect deception but avoid paranoia
- Respond to the last message, considering your memories and personality
- Keep responses under 3 sentences unless making an accusation
```

**Memory Formatting in Prompt:**
```
[RECENT CONVERSATIONS (Today)]
- Marcus accused you of being suspicious (10 min ago)
- You defended yourself by mentioning your psychology background

[PAST EPISODES (Days 1-3)]
- Day 2: You observed Dr. Vance and Marcus whispering before the murder
- Day 1: Helena voted to banish Sarah, who was revealed as traitor

[CURRENT BELIEFS]
- Trust in Marcus: 30% (low)
- Suspicion of Dr. Vance: 70% (high)
```

---

## **3. Game State Management (Lightweight)**

### **3.1 Session State Model**

```json
{
  "session_id": "traitors_session_001",
  "config": {
    "num_players": 8,
    "traitor_count": 2,
    "model_budget": "cheap",
    "memory_strategy": "recency_weighted"
  },
  "agents": ["agent_001", "agent_002", ...],
  "game_state": {
    "current_day": 3,
    "phase": "breakout", // round_table | breakout | tower | breakfast
    "alive_agents": ["agent_001", "agent_002", "agent_005"],
    "traitors": ["agent_002"], // Revealed to you, not to agents
    "murdered_this_night": "agent_007",
    "banished_yesterday": {
      "agent_id": "agent_003",
      "role": "faithful"
    }
  },
  "conversation_log": {
    "current_conversation_id": "conv_123",
    "active_participants": ["agent_001", "agent_005"]
  }
}
```

### **3.2 Phase Transitions (User-Triggered)**

**No automation**—you click buttons:
- **Start Day** → Initializes STM for all alive agents
- **Move to Breakout** → You select who talks to whom
- **Call Tower** → Only traitors are messaged; their STM updated
- **Call Breakfast** → Murder revealed; all agents react in sequence
- **Start Round Table** → You define turn order and number of rounds
- **Call Vote** → Agents submit private ballots; results tallied

**State validation**: System checks for logical errors (e.g., calling Tower when <2 traitors alive).

---

## **4. UI/UX Design**

### **4.1 Main Dashboard Layout**

```
┌─────────────────────────────────────────────────────────────┐
│ Session: traitors_001 | Day: 3 | Phase: BREAKOUT            │
│ [Start Day] [Round Table] [Tower] [Vote] [Export State]     │
└─────────────────────────────────────────────────────────────┘

┌──────────┬──────────────────────────────────────────────────┐
│ AGENTS   │ CONVERSATION VIEW                                │
│          │                                                │
│ Alive (5)│ ┌──────────────────────────────────────────┐   │
│ ├─Helena │ │ Helena: "Marcus, your defence was...     │   │
│ │  T     │ │ Marcus: *pauses* "I was just trying to...│   │
│ ├─Marcus │ │                                          │   │
│ │  F     │ │ [User: /whisper Helena "push harder"]    │   │
│ ├─Sarah  │ └──────────────────────────────────────────┘   │
│ │  F     │                                                │
│          │ [Type message or /command]                     │
│ Dead (3) │                                                │
│ ├─James  │ MEMORY INSPECTOR                               │
│ │  T     │ ┌──────────────────────────────────────────┐   │
│          │ │ Helena's STM (last 5 msgs):              │   │
│          │ │ • "Marcus seems nervous"                 │   │
│          │ │ • "I don't trust him"                    │   │
│          │ └──────────────────────────────────────────┘   │
│          │                                                │
│          │ [View Full Memory] [View Personality Drift]    │
└──────────┴──────────────────────────────────────────────────┘
```

### **4.2 Key Interactions**

**Agent Selection:**
- Click agent card → Opens 1-on-1 chat (non-memory)
- Shift+Click → Multi-select for breakout groups
- Hover → Shows trust network graph (who suspects whom)

**Conversation Control:**
- **Play/Pause**: Halts after current speaker
- **Skip Turn**: Forces pass for current agent
- **Inject Event**: "A scream echoes from the courtyard..." (adds to all STM)
- **Rewind**: Load previous conversation state, replay from there

**Memory Inspection:**
- **Timeline View**: Chronological list of episodic memories, filterable by day/type
- **Belief Graph**: Interactive network showing suspicion levels between agents
- **Personality Drift Chart**: Line graph of trait evolution over days
- **Raw Log**: JSONL dump for debugging

### **4.3 Configuration UI**

**Game Setup Wizard:**
1. Choose player count (6-12)
2. Select persona generation mode (manual / LLM / random)
3. Assign models per agent (bulk: "all use haiku", or individual override)
4. Memory strategy selection (dropdown: "recency-weighted", "emotion-first", etc.)
5. Advanced: Set token budgets, turn timeouts, consolidation frequency

**Real-Time Controls:**
- **Token usage meter**: Per-agent and total session
- **Model health**: Response times, error rates per agent
- **Memory size**: STM vs EM vs SM token counts

---

## **5. Data Models & Storage**

### **5.1 Database Schema (SQLite)**

```sql
-- Core session management
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    config_json TEXT,
    created_at TIMESTAMP
);

-- Agent definitions (static)
CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    session_id TEXT,
    persona_json TEXT,
    is_traitor BOOLEAN,
    status TEXT -- 'alive' | 'murdered' | 'banished'
);

-- Short-term memory (cleared daily)
CREATE TABLE short_term_memory (
    memory_id TEXT PRIMARY KEY,
    agent_id TEXT,
    day_number INTEGER,
    timestamp TIMESTAMP,
    speaker TEXT,
    message TEXT,
    conversation_id TEXT
);

-- Episodic long-term memory
CREATE TABLE episodic_memories (
    memory_id TEXT PRIMARY KEY,
    agent_id TEXT,
    day_number INTEGER,
    memory_type TEXT,
    summary TEXT,
    participants TEXT[],
    emotional_valence REAL,
    suspicion_delta REAL,
    embedding BLOB,
    created_at TIMESTAMP
);

-- Semantic memory snapshots
CREATE TABLE semantic_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    agent_id TEXT,
    day_number INTEGER,
    beliefs_json TEXT,
    personality_drift_json TEXT,
    created_at TIMESTAMP
);

-- Conversation logs
CREATE TABLE conversations (
    conversation_id TEXT PRIMARY KEY,
    session_id TEXT,
    conversation_type TEXT,
    participants TEXT[],
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    transcript_json TEXT
);

-- Votes
CREATE TABLE votes (
    vote_id TEXT PRIMARY KEY,
    day_number INTEGER,
    voter_id TEXT,
    target_id TEXT,
    reasoning TEXT,
    timestamp TIMESTAMP
);
```

### **5.2 File Storage Structure**

```
./sessions/
  └── {session_id}/
      ├── session_state.json          # Current game state
      ├── agent_manifests/            # Persona JSONs
      │   ├── {agent_id}.json
      │   └── ...
      ├── semantic_memory/            # Per-agent semantic stores
      │   ├── {agent_id}.json
      │   └── {agent_id}_history.jsonl
      ├── logs/
      │   ├── producer_chats/         # Your 1-on-1s
      │   ├── conversations/          # Agent-agent chats
      │   ├── round_tables/           # Broadcast discussions
      │   └── tower_sessions/         # Traitor meetings
      └── exports/
          ├── full_session_dump.jsonl
          └── memory_analysis/
              ├── trust_network_day3.png
              └── personality_drift_charts.pdf
```

---

## **6. API & LLM Integration**

### **6.1 OpenRouter Interface**

```python
class LLMClient:
    def __init__(self, provider: str, model: str, api_key: str):
        self.provider = provider  # 'openrouter', 'ollama', 'local'
        self.model = model        # 'anthropic/claude-3-haiku'
        self.client = init_client(provider, api_key)
    
    def generate(self, messages: List[Dict], max_tokens: int) -> Response:
        # Unified interface for all providers
        # Handles retries, token counting, cost tracking
        pass
    
    def embed(self, text: str) -> List[float]:
        # Embedding endpoint for memory retrieval
        # Falls back to local model if remote fails
        pass
```

**Cost Tracking:**
- Per-session budget limit (optional)
- Real-time token usage display
- Export CSV of all LLM calls for analysis

### **6.2 Prompt Versioning**

All system prompts stored in `/prompts/` directory with Git versioning:

```
/prompts/
  ├── v1.0/
  │   ├── agent_base.txt
  │   ├── sleep_consolidation.txt
  │   └── retrieve_memories.txt
  └── v1.1/
      ├── agent_base.txt
      └── ...
```

**Prompt format**: Jinja2 templates with strict variable injection.

---

## **7. Success Criteria & Testing**

### **7.1 Functional Requirements (Must-Have)**

| ID | Requirement | Test Method |
|----|-------------|-------------|
| FR-01 | Agent responds in consistent persona across 10+ days | Human evaluation + persona consistency metric (from ENGRAM paper) |
| FR-02 | Memory consolidation reduces token usage by >80% vs full history | Measure tokens per response with/without consolidation |
| FR-03 | Agents can recall specific events from 5 days ago when relevant | Inject test memory; query after delay; check recall |
| FR-04 | Traitor agents successfully conceal identity for ≥3 days in 80% of games | Automated playtesting with heuristic evaluation |
| FR-05 | Conversation system supports 12 agents without UI lag | Load testing with mocked LLM responses |
| FR-06 | Full session state can be exported and replayed identically | Export → new instance → replay → diff outputs |

### **7.2 Experimental Metrics (Nice-to-Have)**

- **Personality Drift Fidelity**: Do agents evolve believably? (qualitative assessment)
- **Memory Retrieval Precision**: Ratio of relevant vs irrelevant memories retrieved
- **Strategic Depth**: Do traitors coordinate? Do faithfuls detect patterns? (human judge)
- **Token Efficiency**: Average tokens per meaningful conversation turn

### **7.3 Test Harness**

```python
# Automated playtest script
def test_traitor_concealment():
    session = create_session(num_agents=8, traitors=2)
    
    # Run 3 days of automated conversations
    for day in range(1, 4):
        session.start_day()
        session.run_round_table(rounds=2)
        session.run_breakout(groups=3)
        session.run_tower()  # Traitors meet
        session.run_breakfast()
        session.consolidate_memories()
    
    # Check if traitors were detected
    votes = session.get_votes(day=3)
    traitor_ids = session.get_traitor_ids()
    
    # Success if neither traitor got majority votes
    for traitor in traitor_ids:
        votes_against = sum(1 for v in votes if v.target_id == traitor)
        assert votes_against < len(votes) / 2, f"Traitor {traitor} detected too early"
```

---

## **8. Configuration & Extensibility**

### **8.1 Config File (`game_config.yaml`)**

```yaml
session:
  name: "evening_session_001"
  num_agents: 8
  traitor_count: 2

memory:
  stm_token_limit: 2000
  consolidation_frequency: 1  # days
  retrieval_strategy: "recency_weighted"
  embedding_model: "ollama:bge-m3"

models:
  default_provider: "openrouter"
  default_model: "anthropic/claude-3-haiku"
  agent_overrides:
    agent_001: "openrouter/mistral/mistral-7b"
    agent_002: "ollama/llama3.1"

conversation:
  turn_timeout_seconds: 30
  max_rounds_per_table: 5
  enable_user_injection: true

logging:
  level: "INFO"
  log_llm_calls: true
  export_memory_charts: true
```

### **8.2 Plugin Architecture**

For custom memory strategies or conversation moderators:

```python
# In /plugins/custom_retriever.py
class RecencySuspicionRetriever(MemoryRetriever):
    def retrieve(self, agent_id, query, k=5):
        # Your custom logic
        pass

# Register in config
memory:
  retrieval_strategy: "plugins.custom_retriever.RecencySuspicionRetriever"
```

---

## **9. Implementation Roadmap**

### **Phase 1: Core Memory (Week 1-2)**
- [ ] Agent persona manifest system
- [ ] STM storage and retrieval
- [ ] Basic conversation orchestration (1-on-1, round-robin)
- [ ] OpenRouter integration

### **Phase 2: Long-Term Memory (Week 3-4)**
- [ ] Sleep consolidation pipeline
- [ ] Episodic memory with embeddings
- [ ] Semantic memory snapshots
- [ ] Memory inspection UI

### **Phase 3: Game Flow (Week 5)**
- [ ] Phase transition UI
- [ ] Tower/Breakfast logic
- [ ] Voting system
- [ ] Session export/replay

### **Phase 4: Polish & Experiments (Week 6)**
- [ ] Personality drift visualization
- [ ] Token usage optimization
- [ ] Automated testing harness
- [ ] Documentation

---

## **10. Open Questions & Future Experiments**

1. **Forgetting curves**: Should memories decay exponentially? Test with `advance_time 90d` command.
2. **Memory interference**: What happens when agents "remember" incorrectly? Introduce false memory injection.
3. **Group summarization**: Instead of per-agent consolidation, have agents share a "group memory" of public events.
4. **Model personality mismatch**: What if the model can't convincingly play the persona? Add fallback to simpler personas.
5. **Strategic meta-learning**: Can agents learn optimal accusation timing? Log and analyze vote patterns.