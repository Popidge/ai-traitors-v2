# AI Traitors

Multi-agent AI experiment in memory and social deduction, inspired by the BBC TV show "The Traitors".

## Overview

AI Traitors is a web application where multiple AI agents with different personalities play a game of social deduction. The user acts as the "producer/host," directing conversations and observing how agents interact, form memories, and attempt to identify traitors among them.

## Features (Phase 1 - Complete ✅)

### Core Features
- **Agent Persona System**: Create AI agents with detailed personalities, demographics, and communication styles
  - Big Five personality traits (openness, conscientiousness, extraversion, agreeableness, neuroticism)
  - Communication style with tone, tendencies, and speech patterns
  - Role assignment (Traitor/Faithful) with random distribution
- **Short-Term Memory (STM)**: Agents maintain memory of conversations within the current day
  - Automatic memory updates after each conversation turn
  - Memory inspection UI to view agent's recent memories
  - Clear memory functionality for experimentation
- **Conversation Orchestration**: Support for 1-on-1 and round-robin conversations between agents
  - Agent-Agent conversations (private)
  - Round Table conversations (broadcast to all participants)
  - Configurable rounds, tokens, and temperature
- **OpenRouter Integration**: Uses OpenRouter API with configurable models
  - Default: mistralai/mistral-small-creative ($0.10/Mtok input, $0.30/Mtok output)
  - Model budget selection (cheap/balanced/quality)
  - Async HTTP calls with httpx
- **Web Interface**: HTMX-powered UI with real-time updates
  - Dashboard with session management
  - Session view with agent cards and conversation controls
  - Conversation view with streaming message updates
  - Memory inspector for each agent
- **Session Management**: Create, load, save, and delete game sessions
  - Create sessions with configurable player count and traitor count
  - View all sessions with clickable cards
  - Delete sessions with confirmation (removes all associated data)
  - Session metadata (day, phase, creation date)
- **Observability**: Full visibility into agent behavior
  - View conversation logs in real-time
  - Inspect agent short-term memory
  - Track agent roles and status (alive/dead)
  - Real-time streaming of conversation turns

### Recent Improvements (Phase 1 Polish)
- **Dashboard Enhancement**: Sessions now display as clickable cards with metadata instead of raw JSON
- **Memory UI Access**: Added "View Memory" button to each agent card showing last 10 memories
- **Session Deletion**: Added delete functionality to remove sessions and all associated data
- **Data Structure Fix**: Corrected nested directory structure (data/data/ → data/)
- **Code Quality**: Fixed all Pydantic V2 deprecation warnings
- **Prompt Analysis**: Comprehensive documentation of agent prompt construction for Phase 2 planning

## Tech Stack

- **Backend**: FastAPI (async Python web framework)
- **Frontend**: HTMX + Tailwind CSS (via CDN)
- **Storage**: JSON files (sessions, agents, conversations, memories)
- **LLM**: OpenRouter API
- **Package Manager**: uv

## Installation

### Prerequisites

- Python 3.13+
- uv (Python package manager)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd ai-traitors-v2
```

2. Install dependencies:
```bash
uv sync
```

3. Configure environment:
```bash
cp .env.example .env
```

4. Edit `.env` and add your OpenRouter API key:
```env
OPENROUTER_API_KEY=your_actual_api_key_here
OPENROUTER_MODEL=mistralai/mistral-small-creative
```

## Usage

### Starting the Server

```bash
uv run python main.py
```

The server will start on `http://localhost:8000` by default.

### Creating a Session

1. Navigate to the dashboard at `http://localhost:8000`
2. Configure the session:
   - Number of players (4-12)
   - Number of traitors (1-4)
   - Model budget (cheap/balanced/quality)
3. Click "Create Session"

### Adding Agents

1. Go to the session page
2. Fill in the agent details:
   - Name
   - Age
   - Occupation
3. Click "Add Agent"
4. Repeat for all desired agents

### Assigning Roles

1. Once all agents are added, click "Assign Roles"
2. The system will randomly assign traitor roles to agents
3. Roles are displayed next to agent names (T = Traitor, F = Faithful)

### Starting a Conversation

1. Select conversation type (Agent-Agent or Round Table)
2. Select participants (Ctrl/Cmd+click for multiple)
3. Optionally add an initial message
4. Click "Start Conversation"

### Running a Conversation

1. On the conversation page, configure:
   - Number of rounds
   - Max tokens per response
   - Temperature (creativity)
2. Click "Run Round"
3. Watch as agents respond in sequence
4. View agent memories in the Memory Inspector

## Project Structure

```
ai-traitors-v2/
├── main.py                          # FastAPI app entry point
├── pyproject.toml                   # Dependencies
├── .env.example                     # Environment variables template
├── src/
│   ├── config.py                    # Configuration management
│   ├── models/                      # Data models
│   │   ├── agent.py
│   │   ├── conversation.py
│   │   ├── memory.py
│   │   └── session.py
│   ├── storage/                     # JSON storage layer
│   │   └── json_store.py
│   ├── llm/                        # LLM integration
│   │   ├── openrouter_client.py
│   │   └── prompts.py
│   ├── agents/                      # Agent management
│   │   ├── persona_manager.py
│   │   └── memory_manager.py
│   ├── conversation/                 # Conversation orchestration
│   │   └── orchestrator.py
│   └── api/                        # API routes
│       └── routes.py
├── templates/                       # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── session.html
│   └── conversation.html
├── data/                            # JSON storage
│   ├── sessions/
│   ├── agents/
│   ├── conversations/
│   └── memories/
├── example_personas/                # Example agent personas
│   ├── helena_vance.json
│   ├── marcus_reed.json
│   └── sarah_chen.json
└── tests/                           # Test files
```

## API Endpoints

### Sessions
- `POST /api/sessions` - Create a new session
- `GET /api/sessions` - List all sessions
- `GET /api/sessions/{session_id}` - Get session details
- `DELETE /api/sessions/{session_id}` - Delete a session

### Agents
- `POST /api/sessions/{session_id}/agents` - Add an agent to a session
- `GET /api/sessions/{session_id}/agents` - List agents in a session
- `GET /api/agents/{agent_id}` - Get agent details
- `PUT /api/agents/{agent_id}` - Update an agent
- `POST /api/sessions/{session_id}/assign-roles` - Assign traitor roles

### Conversations
- `POST /api/sessions/{session_id}/conversations` - Start a conversation
- `GET /api/conversations/{conversation_id}` - Get conversation details
- `POST /api/conversations/{conversation_id}/run` - Run a round-robin conversation
- `POST /api/conversations/{conversation_id}/message` - Add a message

### Memory
- `GET /api/agents/{agent_id}/memory` - Get agent's short-term memory
- `DELETE /api/agents/{agent_id}/memory` - Clear agent's memory

## Example Personas

The project includes three example personas for testing:

1. **Dr. Helena Vance** - Forensic Psychologist, analytical and observant
2. **Marcus Reed** - Investigative Journalist, direct and challenging
3. **Sarah Chen** - Software Engineer, logical and precise

You can use these as templates or import them into your sessions.

## Development

### Running Tests

```bash
uv run pytest tests/
```

### Code Style

```bash
uv run black src/
uv run ruff check src/
```

## Configuration

All configuration is done via environment variables in the `.env` file:

- `OPENROUTER_API_KEY` - Your OpenRouter API key (required)
- `OPENROUTER_MODEL` - Model to use (default: mistralai/mistral-small-creative)
- `HOST` - Server host (default: 0.0.0.0)
- `PORT` - Server port (default: 8000)
- `DEBUG` - Enable debug mode (default: false)
- `STM_TOKEN_LIMIT` - Short-term memory token limit (default: 2000)

## Implementation Status

### Phase 1: Core Foundation ✅ COMPLETE

**Completed Features:**
- ✅ Agent persona system with Big Five personality traits
- ✅ Short-term memory (STM) with automatic updates
- ✅ Conversation orchestration (1-on-1 and round-robin)
- ✅ OpenRouter API integration with configurable models
- ✅ HTMX-powered web interface with real-time updates
- ✅ Session management (create, view, delete)
- ✅ Memory inspection UI for each agent
- ✅ Role assignment (Traitor/Faithful)
- ✅ Agent status tracking (alive/dead)
- ✅ JSON-based storage system
- ✅ Pydantic V2 compatibility (no deprecation warnings)

**Technical Achievements:**
- Async FastAPI backend with proper error handling
- Modular architecture (models, storage, agents, conversation, API layers)
- HTMX for dynamic UI updates without complex JavaScript
- Comprehensive prompt construction system for agent responses
- Clean separation of concerns with manager classes
- Test suite with 100% pass rate

### Phase 2: Long-Term Memory & Game Flow (Next)

**Planned Features:**
- ⏳ Episodic memory with vector embeddings
- ⏳ Semantic memory for persistent beliefs
- ⏳ Sleep consolidation process (STM → EM)
- ⏳ Memory retrieval with semantic search
- ⏳ Tower meetings (traitor-only conversations)
- ⏳ Breakfast reveals (murder announcements)
- ⏳ Voting system with private ballots
- ⏳ Location/context awareness in prompts
- ⏳ Memory filtering by conversation type

**Design Considerations:**
- Implement location context to prevent agents assuming everyone is always present
- Filter memories by conversation context (tower vs breakfast vs private)
- Add participant awareness to prompts (who's actually in the room)
- Maintain secrecy: traitor meetings shouldn't be in faithful agents' memories

### Phase 3: Advanced Features (Future)

**Planned Features:**
- ⏳ Phase transition automation
- ⏳ Session export and replay functionality
- ⏳ Personality drift visualization
- ⏳ Trust network graphs
- ⏳ Token usage optimization and analytics
- ⏳ Automated testing harness
- ⏳ Configuration UI for memory strategies

### Architecture Notes

**Current Implementation:**
- **Storage**: JSON files (sessions, agents, conversations, memories)
- **Memory**: Short-term only (cleared daily, no persistence across days)
- **Conversation Types**: Agent-Agent (private), Round Table (broadcast)
- **Prompt Construction**: Persona + STM + Game State + Instructions
- **Context Leakage**: Known issue - agents see all alive players, not just participants

**Planned for Phase 2:**
- **Storage**: SQLite with vector embeddings for semantic search
- **Memory**: Three-tier system (STM → Episodic → Semantic)
- **Conversation Types**: Add Tower (traitor-only), Breakfast (all agents)
- **Prompt Construction**: Add location context, participant filtering, memory filtering
- **Context Awareness**: Explicit location and participant information in prompts

## License

MIT

## Contributing

This is a personal project for experimentation. Contributions welcome via pull requests.
