# Phase 1 Implementation Plan - AI Traitors

## Executive Summary

Phase 1 focuses on building the core foundation for multi-agent AI conversations with memory management. This includes agent personas, OpenRouter integration, conversation orchestration, and a web interface with real-time updates using HTMX polling.

## Tech Stack

### Backend
- **Framework**: FastAPI (async support, modern Python web framework)
- **Language**: Python 3.13+
- **Package Manager**: uv (fast Python package installer)
- **API Integration**: OpenRouter API with httpx for async HTTP calls
- **Storage**: JSON files (sessions, agents, conversations, memories)
- **Configuration**: python-dotenv for environment variables

### Frontend
- **Framework**: HTMX (hypertext-driven web applications)
- **Styling**: Tailwind CSS (via CDN for simplicity)
- **Templates**: Jinja2 (FastAPI's default template engine)
- **Real-time Updates**: HTMX polling (confirmed approach)

### Key Dependencies
```toml
fastapi = "^0.115.0"
uvicorn = {extras = ["standard"], version = "^0.32.0"}
jinja2 = "^3.1.0"
httpx = "^0.27.0"
python-dotenv = "^1.0.0"
pydantic = "^2.9.0"
```

## Architecture Overview

```mermaid
graph TB
    subgraph "Frontend (HTMX)"
        UI[Web Interface]
    end
    
    subgraph "Backend (FastAPI)"
        API[REST API Endpoints]
        CONV[Conversation Engine]
        MEM[Memory Manager]
        LLM[OpenRouter Client]
    end
    
    subgraph "Storage (JSON)"
        SESSIONS[Session Data]
        AGENTS[Agent Personas]
        CONVS[Conversation Logs]
        MEMS[Memory Stores]
    end
    
    UI -->|HTMX Requests| API
    API --> CONV
    API --> MEM
    CONV --> LLM
    LLM -->|Generate Responses| CONV
    CONV --> MEM
    MEM --> SESSIONS
    MEM --> AGENTS
    CONV --> CONVS
    MEM --> MEMS
```

## Project Structure

```
ai-traitors-v2/
├── main.py                          # FastAPI app entry point
├── pyproject.toml                   # Dependencies
├── .env.example                     # Environment variables template
├── .gitignore
├── README.md
├── plans/
│   └── phase1-implementation-plan.md
├── src/
│   ├── __init__.py
│   ├── config.py                    # Configuration management
│   ├── models/
│   │   ├── __init__.py
│   │   ├── agent.py                 # Agent and Persona models
│   │   ├── conversation.py          # Conversation models
│   │   ├── memory.py                # Memory models (STM)
│   │   └── session.py               # Session state model
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── json_store.py            # JSON file storage handler
│   │   └── paths.py                 # Path management
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── openrouter_client.py     # OpenRouter API client
│   │   └── prompts.py               # System prompt templates
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── persona_manager.py       # Persona generation/management
│   │   └── memory_manager.py        # STM operations
│   ├── conversation/
│   │   ├── __init__.py
│   │   ├── orchestrator.py          # Conversation flow control
│   │   └── types.py                 # Conversation types (1-on-1, round-robin)
│   └── api/
│       ├── __init__.py
│       ├── routes.py                # API route definitions
│       └── dependencies.py         # FastAPI dependencies
├── templates/
│   ├── base.html                    # Base template with HTMX
│   ├── index.html                   # Dashboard
│   ├── session.html                 # Session view
│   ├── conversation.html            # Conversation view
│   └── partials/
│       ├── agent_card.html          # Agent card component
│       ├── message.html             # Message component
│       └── memory_inspector.html    # Memory view component
├── static/
│   └── css/
│       └── styles.css               # Custom styles
├── data/
│   ├── sessions/                    # Session JSON files
│   ├── agents/                      # Agent persona JSONs
│   ├── conversations/               # Conversation logs
│   └── memories/                    # Memory JSON files
└── tests/
    ├── __init__.py
    ├── test_agent.py
    ├── test_conversation.py
    └── test_memory.py
```

## Core Components

### 1. Agent Persona System

**File**: `src/models/agent.py`

```python
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from enum import Enum

class Role(str, Enum):
    TRAITOR = "traitor"
    FAITHFUL = "faithful"
    UNKNOWN = "unknown"

class Demographics(BaseModel):
    age: int
    occupation: str
    background: str

class PersonalityTraits(BaseModel):
    openness: float = Field(ge=0.0, le=1.0)
    conscientiousness: float = Field(ge=0.0, le=1.0)
    extraversion: float = Field(ge=0.0, le=1.0)
    agreeableness: float = Field(ge=0.0, le=1.0)
    neuroticism: float = Field(ge=0.0, le=1.0)

class CommunicationStyle(BaseModel):
    tone: str
    tendencies: List[str]
    speech_patterns: List[str]

class Persona(BaseModel):
    agent_id: str
    name: str
    demographics: Demographics
    personality_traits: PersonalityTraits
    communication_style: CommunicationStyle
    role: Role = Role.UNKNOWN

class Agent(BaseModel):
    persona: Persona
    is_alive: bool = True
    stm: List[Dict] = []  # Short-term memory
```

### 2. Memory System (Short-Term)

**File**: `src/models/memory.py`

```python
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime

class Message(BaseModel):
    speaker: str
    content: str
    timestamp: datetime
    conversation_id: str

class ShortTermMemory(BaseModel):
    agent_id: str
    day: int
    messages: List[Message] = []
    current_context: Dict = {}
```

### 3. Conversation Models

**File**: `src/models/conversation.py`

```python
from pydantic import BaseModel
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum

class ConversationType(str, Enum):
    USER_AGENT = "user_agent"
    AGENT_AGENT = "agent_agent"
    ROUND_TABLE = "round_table"

class Conversation(BaseModel):
    conversation_id: str
    conversation_type: ConversationType
    participants: List[str]
    messages: List[Dict] = []
    created_at: datetime
    status: Literal["active", "paused", "completed"] = "active"
```

### 4. OpenRouter Client

**File**: `src/llm/openrouter_client.py`

```python
import httpx
from typing import List, Dict, Optional
import os

class OpenRouterClient:
    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1"
        self.model = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-small-creative")
    
    async def generate(
        self,
        messages: List[Dict],
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> str:
        """Generate response from OpenRouter API"""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
```

### 5. System Prompt Generation

**File**: `src/llm/prompts.py`

```python
from typing import Dict
from src.models.agent import Persona

def build_agent_prompt(persona: Persona, memories: str, game_state: Dict) -> str:
    """Build system prompt for an agent"""
    prompt = f"""You are {persona.name}, a {persona.demographics.age}-year-old {persona.demographics.occupation}. {persona.demographics.background}

Your personality traits:
- Openness: {persona.personality_traits.openness}
- Conscientiousness: {persona.personality_traits.conscientiousness}
- Extraversion: {persona.personality_traits.extraversion}
- Agreeableness: {persona.personality_traits.agreeableness}
- Neuroticism: {persona.personality_traits.neuroticism}

Communication style: {persona.communication_style.tone}
Tendencies: {', '.join(persona.communication_style.tendencies)}
Speech patterns: {', '.join(persona.communication_style.speech_patterns)}

CURRENT GAME STATE:
Day: {game_state.get('day', 1)}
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
"""
    return prompt
```

### 6. Conversation Orchestrator

**File**: `src/conversation/orchestrator.py`

```python
from typing import List, Dict, Optional
from src.models.agent import Agent
from src.models.conversation import Conversation, ConversationType
from src.llm.openrouter_client import OpenRouterClient
from src.llm.prompts import build_agent_prompt

class ConversationOrchestrator:
    def __init__(self, llm_client: OpenRouterClient):
        self.llm_client = llm_client
    
    async def start_conversation(
        self,
        agents: List[Agent],
        conversation_type: ConversationType,
        initial_message: Optional[str] = None
    ) -> Conversation:
        """Start a new conversation between agents"""
        conv = Conversation(
            conversation_id=f"conv_{len(agents)}_{datetime.now().isoformat()}",
            conversation_type=conversation_type,
            participants=[a.persona.agent_id for a in agents],
            created_at=datetime.now()
        )
        
        if initial_message:
            conv.messages.append({
                "speaker": "user",
                "content": initial_message,
                "timestamp": datetime.now().isoformat()
            })
        
        return conv
    
    async def get_agent_response(
        self,
        agent: Agent,
        conversation_history: List[Dict],
        game_state: Dict
    ) -> str:
        """Get a response from an agent"""
        # Build system prompt
        system_prompt = build_agent_prompt(
            agent.persona,
            self._format_memories(agent.stm),
            game_state
        )
        
        # Build message history
        messages = [{"role": "system", "content": system_prompt}]
        for msg in conversation_history:
            role = "user" if msg["speaker"] != agent.persona.agent_id else "assistant"
            messages.append({"role": role, "content": msg["content"]})
        
        # Generate response
        response = await self.llm_client.generate(messages)
        
        # Update STM
        agent.stm.append({
            "speaker": agent.persona.agent_id,
            "content": response,
            "timestamp": datetime.now().isoformat()
        })
        
        return response
    
    async def run_round_robin(
        self,
        agents: List[Agent],
        conversation: Conversation,
        rounds: int = 1,
        game_state: Optional[Dict] = None
    ) -> List[Dict]:
        """Run a round-robin conversation"""
        results = []
        alive_agents = [a for a in agents if a.is_alive]
        
        for round_num in range(rounds):
            for agent in alive_agents:
                response = await self.get_agent_response(
                    agent,
                    conversation.messages,
                    game_state or {}
                )
                
                message = {
                    "speaker": agent.persona.agent_id,
                    "content": response,
                    "timestamp": datetime.now().isoformat(),
                    "round": round_num + 1
                }
                
                conversation.messages.append(message)
                results.append(message)
        
        return results
    
    def _format_memories(self, stm: List[Dict]) -> str:
        """Format short-term memories for prompt"""
        if not stm:
            return "No recent memories."
        
        formatted = "Recent conversations:\n"
        for msg in stm[-5:]:  # Last 5 messages
            formatted += f"- {msg['speaker']}: {msg['content']}\n"
        
        return formatted
```

### 7. JSON Storage System

**File**: `src/storage/json_store.py`

```python
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

class JSONStore:
    def __init__(self, base_path: str = "data"):
        self.base_path = Path(base_path)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Create necessary directories"""
        self.base_path.mkdir(exist_ok=True)
        (self.base_path / "sessions").mkdir(exist_ok=True)
        (self.base_path / "agents").mkdir(exist_ok=True)
        (self.base_path / "conversations").mkdir(exist_ok=True)
        (self.base_path / "memories").mkdir(exist_ok=True)
    
    def save_session(self, session_id: str, data: Dict):
        """Save session state to JSON"""
        path = self.base_path / "sessions" / f"{session_id}.json"
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def load_session(self, session_id: str) -> Optional[Dict]:
        """Load session state from JSON"""
        path = self.base_path / "sessions" / f"{session_id}.json"
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None
    
    def save_agent(self, agent_id: str, data: Dict):
        """Save agent persona to JSON"""
        path = self.base_path / "agents" / f"{agent_id}.json"
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def load_agent(self, agent_id: str) -> Optional[Dict]:
        """Load agent persona from JSON"""
        path = self.base_path / "agents" / f"{agent_id}.json"
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None
    
    def save_conversation(self, conversation_id: str, data: Dict):
        """Save conversation log to JSON"""
        path = self.base_path / "conversations" / f"{conversation_id}.json"
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def load_conversation(self, conversation_id: str) -> Optional[Dict]:
        """Load conversation log from JSON"""
        path = self.base_path / "conversations" / f"{conversation_id}.json"
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None
    
    def list_sessions(self) -> List[str]:
        """List all session IDs"""
        sessions_dir = self.base_path / "sessions"
        return [f.stem for f in sessions_dir.glob("*.json")]
```

### 8. FastAPI Backend

**File**: `src/api/routes.py`

```python
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from typing import List, Dict, Optional
from src.models.agent import Agent, Persona
from src.models.conversation import Conversation, ConversationType
from src.models.session import Session
from src.storage.json_store import JSONStore
from src.conversation.orchestrator import ConversationOrchestrator
from src.llm.openrouter_client import OpenRouterClient

router = APIRouter()
store = JSONStore()
llm_client = OpenRouterClient()
orchestrator = ConversationOrchestrator(llm_client)

@router.get("/", response_class=HTMLResponse)
async def index():
    """Render main dashboard"""
    from fastapi.templating import Jinja2Templates
    templates = Jinja2Templates(directory="templates")
    return templates.TemplateResponse("index.html", {"request": {}})

@router.post("/api/sessions")
async def create_session(config: Dict):
    """Create a new game session"""
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_data = {
        "session_id": session_id,
        "config": config,
        "agents": [],
        "game_state": {
            "day": 1,
            "phase": "setup",
            "alive_agents": []
        },
        "created_at": datetime.now().isoformat()
    }
    store.save_session(session_id, session_data)
    return {"session_id": session_id, "session": session_data}

@router.get("/api/sessions")
async def list_sessions():
    """List all sessions"""
    sessions = store.list_sessions()
    return {"sessions": sessions}

@router.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session details"""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session

@router.post("/api/sessions/{session_id}/agents")
async def add_agent(session_id: str, persona: Persona):
    """Add an agent to a session"""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    agent_data = persona.model_dump()
    store.save_agent(persona.agent_id, agent_data)
    
    session["agents"].append(persona.agent_id)
    session["game_state"]["alive_agents"].append(persona.agent_id)
    store.save_session(session_id, session)
    
    return {"agent_id": persona.agent_id}

@router.post("/api/sessions/{session_id}/conversations")
async def start_conversation(
    session_id: str,
    conversation_type: ConversationType,
    participants: List[str],
    initial_message: Optional[str] = None
):
    """Start a new conversation"""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Load agents
    agents = []
    for agent_id in participants:
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agent = Agent(**agent_data)
            agents.append(agent)
    
    # Start conversation
    conversation = await orchestrator.start_conversation(
        agents,
        conversation_type,
        initial_message
    )
    
    # Save conversation
    conv_data = conversation.model_dump()
    store.save_conversation(conversation.conversation_id, conv_data)
    
    return {"conversation_id": conversation.conversation_id, "conversation": conv_data}

@router.post("/api/conversations/{conversation_id}/messages")
async def add_message(conversation_id: str, message: Dict):
    """Add a message to a conversation"""
    conversation_data = store.load_conversation(conversation_id)
    if not conversation_data:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    conversation_data["messages"].append(message)
    store.save_conversation(conversation_id, conversation_data)
    
    return {"status": "success"}

@router.post("/api/conversations/{conversation_id}/run")
async def run_conversation(
    conversation_id: str,
    rounds: int = 1,
    session_id: Optional[str] = None
):
    """Run a round-robin conversation"""
    conversation_data = store.load_conversation(conversation_id)
    if not conversation_data:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    # Load session for game state
    game_state = {}
    if session_id:
        session = store.load_session(session_id)
        if session:
            game_state = session.get("game_state", {})
    
    # Load agents
    agents = []
    for agent_id in conversation_data["participants"]:
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agent = Agent(**agent_data)
            agents.append(agent)
    
    # Run conversation
    conversation = Conversation(**conversation_data)
    results = await orchestrator.run_round_robin(
        agents,
        conversation,
        rounds,
        game_state
    )
    
    # Save updated conversation
    conversation_data["messages"].extend(results)
    store.save_conversation(conversation_id, conversation_data)
    
    return {"results": results}
```

### 9. Frontend Templates

**File**: `templates/base.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Traitors</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://unpkg.com/htmx.org@1.9.10"></script>
</head>
<body class="bg-gray-900 text-gray-100 min-h-screen">
    <nav class="bg-gray-800 border-b border-gray-700">
        <div class="max-w-7xl mx-auto px-4 py-4">
            <div class="flex items-center justify-between">
                <h1 class="text-2xl font-bold text-red-500">AI Traitors</h1>
                <div class="space-x-4">
                    <a href="/" class="text-gray-300 hover:text-white">Dashboard</a>
                    <a href="/sessions" class="text-gray-300 hover:text-white">Sessions</a>
                </div>
            </div>
        </div>
    </nav>
    <main class="max-w-7xl mx-auto px-4 py-8">
        {% block content %}{% endblock %}
    </main>
</body>
</html>
```

**File**: `templates/index.html`

```html
{% extends "base.html" %}

{% block content %}
<div class="mb-8">
    <h2 class="text-3xl font-bold mb-4">Welcome to AI Traitors</h2>
    <p class="text-gray-400 mb-6">Multi-agent AI experiment in memory and social deduction</p>
    
    <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div class="bg-gray-800 rounded-lg p-6 border border-gray-700">
            <h3 class="text-xl font-semibold mb-4">Create New Session</h3>
            <form hx-post="/api/sessions" hx-target="#session-result" hx-swap="innerHTML">
                <div class="mb-4">
                    <label class="block text-sm font-medium mb-2">Number of Players</label>
                    <input type="number" name="num_players" value="8" min="4" max="12" 
                           class="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2">
                </div>
                <div class="mb-4">
                    <label class="block text-sm font-medium mb-2">Number of Traitors</label>
                    <input type="number" name="traitor_count" value="2" min="1" max="4" 
                           class="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2">
                </div>
                <button type="submit" 
                        class="w-full bg-red-600 hover:bg-red-700 text-white font-bold py-2 px-4 rounded">
                    Create Session
                </button>
            </form>
            <div id="session-result" class="mt-4"></div>
        </div>
        
        <div class="bg-gray-800 rounded-lg p-6 border border-gray-700">
            <h3 class="text-xl font-semibold mb-4">Recent Sessions</h3>
            <div id="sessions-list" hx-get="/api/sessions" hx-trigger="load" 
                 hx-swap="innerHTML">
                <p class="text-gray-500">Loading sessions...</p>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

## Implementation Steps

### Step 1: Project Setup
1. Update `pyproject.toml` with dependencies
2. Create project directory structure
3. Create `.env.example` file
4. Update `.gitignore`

### Step 2: Core Models
1. Implement Agent and Persona models
2. Implement Conversation models
3. Implement Memory models (STM)
4. Implement Session model

### Step 3: Storage Layer
1. Implement JSONStore class
2. Create path management utilities
3. Add session persistence
4. Add agent persistence
5. Add conversation persistence

### Step 4: LLM Integration
1. Implement OpenRouter client
2. Add async support with httpx
3. Implement system prompt templates
4. Add error handling and retries

### Step 5: Agent System
1. Implement persona manager
2. Implement memory manager (STM)
3. Add agent initialization
4. Add role assignment logic

### Step 6: Conversation Engine
1. Implement conversation orchestrator
2. Add 1-on-1 conversation support
3. Add round-robin conversation support
4. Add message handling and STM updates

### Step 7: FastAPI Backend
1. Set up FastAPI application
2. Implement API routes
3. Add CORS middleware
4. Add error handling

### Step 8: Frontend
1. Create base template with HTMX
2. Create dashboard page
3. Create session view page
4. Create conversation view page
5. Add real-time updates with HTMX

### Step 9: Testing
1. Write unit tests for models
2. Write integration tests for API
3. Test conversation flow
4. Test memory operations

### Step 10: Documentation
1. Update README with setup instructions
2. Add API documentation
3. Add usage examples
4. Create example agent personas

## Key Features for Phase 1

### Must-Have
- ✅ Agent persona system with JSON storage
- ✅ OpenRouter integration with async support
- ✅ Short-term memory (STM) for agents
- ✅ 1-on-1 and round-robin conversations
- ✅ FastAPI backend with REST API
- ✅ HTMX frontend with real-time updates
- ✅ Session management (create, load, save)
- ✅ Conversation logging
- ✅ Environment configuration (.env)

### Nice-to-Have (if time permits)
- Conversation pause/resume
- Memory inspection UI
- Token usage tracking
- Multiple conversation types (agent-agent, round-table)
- Agent status indicators (alive/dead)

## Testing Strategy

### Unit Tests
- Test model validation
- Test storage operations
- Test prompt generation
- Test memory formatting

### Integration Tests
- Test full conversation flow
- Test session lifecycle
- Test agent response generation
- Test API endpoints

### Manual Testing
- Create a session with multiple agents
- Run conversations between agents
- Verify memory updates
- Check UI responsiveness

## Success Criteria

Phase 1 is complete when:
1. ✅ Users can create a new game session via web UI
2. ✅ Users can add agents with personas to a session
3. ✅ Users can start 1-on-1 conversations between agents
4. ✅ Users can run round-robin conversations
5. ✅ Agents maintain short-term memory across conversations
6. ✅ All conversations are logged to JSON files
7. ✅ Sessions can be saved and loaded
8. ✅ The UI shows real-time conversation updates

## Next Steps (Phase 2 Preview)

- Long-term memory (episodic and semantic)
- Sleep consolidation process
- Memory retrieval with embeddings
- Tower meetings (traitor-only)
- Breakfast reveals
- Voting system
- Phase transitions

## Questions for Review

1. Should we implement conversation streaming (SSE) or use HTMX polling for real-time updates?
2. Do you want to include example agent personas in the initial commit?
3. Should we add basic authentication/authorization for session management?
4. Do you want to include a CLI tool for running conversations without the web UI?
5. Should we implement conversation replay functionality in Phase 1?
