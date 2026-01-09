"""FastAPI routes for AI Traitors."""

from fastapi import APIRouter, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from typing import List, Dict, Any, Optional
from datetime import datetime
import uuid
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from src.models.agent import Agent, Persona, Role
from src.models.conversation import Conversation, ConversationType
from src.models.session import Session, SessionConfig, GameState
from src.storage.json_store import JSONStore
from src.agents.persona_manager import PersonaManager
from src.agents.memory_manager import MemoryManager
from src.conversation.orchestrator import ConversationOrchestrator
from src.conversation.voting_system import VotingSystem
from src.config import config

router = APIRouter()
store = JSONStore()
persona_manager = PersonaManager(store)
memory_manager = MemoryManager(store)
orchestrator = ConversationOrchestrator(store=store, memory_manager=memory_manager)
voting_system = VotingSystem(
    memory_manager=memory_manager,
    json_store=store
)
templates = Jinja2Templates(directory=config.TEMPLATES_DIR)


# ===== HTML Routes =====

@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render main dashboard."""
    sessions = store.list_sessions()
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "sessions": sessions}
    )


@router.get("/sessions/{session_id}", response_class=HTMLResponse)
async def session_view(request: Request, session_id: str):
    """Render session view."""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Load agents
    agents = []
    for agent_id in session.get("agents", []):
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))

    return templates.TemplateResponse(
        "session.html",
        {
            "request": request,
            "session": session,
            "agents": agents,
            "config": config
        }
    )


@router.get("/conversations/{conversation_id}", response_class=HTMLResponse)
async def conversation_view(request: Request, conversation_id: str, session_id: str = ""):
    """Render conversation view."""
    logger.info(f"Rendering conversation view: conversation_id={conversation_id}, session_id={session_id}")
    conv_data = store.load_conversation(conversation_id)
    if not conv_data:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = Conversation(**conv_data)

    # Load agents
    agents = []
    for agent_id in conversation.participants:
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))

    return templates.TemplateResponse(
        "conversation.html",
        {
            "request": request,
            "conversation": conversation,
            "agents": agents,
            "session_id": session_id
        }
    )


# ===== Session API =====

@router.post("/api/sessions")
async def create_session(
    request: Request,
    num_players: int = Form(...),
    traitor_count: int = Form(...),
    model_budget: str = Form(...)
):
    """Create a new game session."""
    logger.info(f"Creating session with num_players={num_players}, traitor_count={traitor_count}, model_budget={model_budget}")
    
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger.info(f"Generated session_id: {session_id}")

    session_config = SessionConfig(
        num_players=num_players,
        traitor_count=traitor_count,
        model_budget=model_budget
    )
    game_state = GameState()

    session = Session(
        session_id=session_id,
        config=session_config,
        agents=[],
        game_state=game_state
    )

    store.save_session(session_id, session.model_dump(mode='json'))
    logger.info(f"Session {session_id} created successfully")
    
    redirect_url = f"/sessions/{session_id}"
    logger.info(f"Setting X-Redirect header to: {redirect_url}")
    
    response = JSONResponse(
        content={"session_id": session_id, "session": session.model_dump(mode='json')},
        headers={"X-Redirect": redirect_url}
    )
    return response


@router.get("/api/sessions")
async def list_sessions():
    """List all sessions as HTML for HTMX."""
    sessions = store.list_sessions()
    
    if not sessions:
        return HTMLResponse(content='<p class="text-gray-500">No sessions yet. Create one to get started!</p>')
    
    sessions_html = ""
    for session_id in sessions:
        session_data = store.load_session(session_id)
        if session_data:
            # Format creation date if available
            created_at = session_data.get("created_at", "")
            if created_at:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(created_at)
                    created_at = dt.strftime("%b %d, %Y %H:%M")
                except:
                    pass
            
            day = session_data.get("game_state", {}).get("day", 1)
            phase = session_data.get("game_state", {}).get("phase", "setup").capitalize()
            agent_count = len(session_data.get("agents", []))
            
            sessions_html += f"""
                <div class="bg-gray-700 rounded p-4 hover:bg-gray-600 transition-colors">
                    <div class="flex justify-between items-start">
                        <a href="/sessions/{session_id}" class="flex-1">
                            <div class="flex justify-between items-start">
                                <div>
                                    <h4 class="font-semibold text-white">{session_id}</h4>
                                    <p class="text-sm text-gray-400">Day {day} • {phase}</p>
                                    <p class="text-xs text-gray-500 mt-1">Created: {created_at}</p>
                                </div>
                                <span class="bg-gray-600 text-xs px-2 py-1 rounded">{agent_count} agents</span>
                            </div>
                        </a>
                        <button
                            hx-delete="/api/sessions/{session_id}"
                            hx-target="#sessions-list"
                            hx-swap="outerHTML"
                            hx-include="this"
                            hx-confirm="Are you sure you want to delete this session and all its data?"
                            class="ml-3 text-red-500 hover:text-red-400 text-xs font-semibold"
                            title="Delete session"
                        >
                            ✕
                        </button>
                    </div>
                </div>
            """
    
    return HTMLResponse(content=sessions_html)


@router.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session details."""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and all associated data."""
    logger.info(f"Deleting session {session_id}")
    
    # Load session to get associated data
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Delete all agents associated with this session
    agent_ids = session.get("agents", [])
    for agent_id in agent_ids:
        store.delete_agent(agent_id)
        logger.info(f"Deleted agent {agent_id}")
    
    # Delete all conversations associated with this session
    conversation_ids = session.get("conversations", [])
    for conv_id in conversation_ids:
        store.delete_conversation(conv_id)
        logger.info(f"Deleted conversation {conv_id}")
    
    # Delete the session itself
    success = store.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete session")
    
    logger.info(f"Session {session_id} and all associated data deleted successfully")
    
    # Return updated sessions list
    sessions = store.list_sessions()
    if not sessions:
        return HTMLResponse(content='<p class="text-gray-500">No sessions yet. Create one to get started!</p>')
    
    sessions_html = ""
    for session_id in sessions:
        session_data = store.load_session(session_id)
        if session_data:
            created_at = session_data.get("created_at", "")
            if created_at:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(created_at)
                    created_at = dt.strftime("%b %d, %Y %H:%M")
                except:
                    pass
            
            day = session_data.get("game_state", {}).get("day", 1)
            phase = session_data.get("game_state", {}).get("phase", "setup").capitalize()
            agent_count = len(session_data.get("agents", []))
            
            sessions_html += f"""
                <div class="bg-gray-700 rounded p-4 hover:bg-gray-600 transition-colors">
                    <div class="flex justify-between items-start">
                        <a href="/sessions/{session_id}" class="flex-1">
                            <div class="flex justify-between items-start">
                                <div>
                                    <h4 class="font-semibold text-white">{session_id}</h4>
                                    <p class="text-sm text-gray-400">Day {day} • {phase}</p>
                                    <p class="text-xs text-gray-500 mt-1">Created: {created_at}</p>
                                </div>
                                <span class="bg-gray-600 text-xs px-2 py-1 rounded">{agent_count} agents</span>
                            </div>
                        </a>
                        <button
                            hx-delete="/api/sessions/{session_id}"
                            hx-target="#sessions-list"
                            hx-swap="outerHTML"
                            hx-include="this"
                            hx-confirm="Are you sure you want to delete this session and all its data?"
                            class="ml-3 text-red-500 hover:text-red-400 text-xs font-semibold"
                            title="Delete session"
                        >
                            ✕
                        </button>
                    </div>
                </div>
            """
    
    return HTMLResponse(content=sessions_html)


# ===== Agent API =====

@router.post("/api/sessions/{session_id}/agents")
async def add_agent(
    request: Request,
    session_id: str,
    name: str = Form(...),
    age: int = Form(...),
    occupation: str = Form(...)
):
    """Add an agent to a session."""
    logger.info(f"Adding agent to session {session_id}: name={name}, age={age}, occupation={occupation}")
    
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Create persona using persona_manager (which generates agent_id automatically)
    persona = persona_manager.create_persona(
        name=name,
        age=age,
        occupation=occupation,
        background=""
    )
    agent = persona_manager.create_agent(persona)

    # Save agent
    persona_manager.save_agent(agent)

    # Update session
    session["agents"].append(agent.persona.agent_id)
    session["game_state"]["alive_agents"].append(agent.persona.agent_id)
    store.save_session(session_id, session)

    logger.info(f"Agent {agent.persona.agent_id} added to session {session_id}")
    
    # Return HTML for HTMX to append to agents list
    return HTMLResponse(content=f"""
        <div class="bg-gray-700 rounded p-3 hover:bg-gray-600 transition-colors">
            <div class="flex items-center justify-between">
                <div>
                    <h4 class="font-semibold">{agent.persona.name}</h4>
                    <p class="text-sm text-gray-400">{agent.persona.demographics.occupation}</p>
                </div>
                <div class="flex items-center space-x-2">
                    <span class="bg-gray-600 text-xs px-2 py-1 rounded">?</span>
                    <span class="bg-green-600 text-xs px-2 py-1 rounded">Alive</span>
                </div>
            </div>
        </div>
    """)


@router.get("/api/sessions/{session_id}/agents")
async def list_session_agents(session_id: str):
    """List all agents in a session."""
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    agents = []
    for agent_id in session.get("agents", []):
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(agent_data)

    # Return HTML for HTMX to update participants select
    options_html = ""
    for agent in agents:
        options_html += f'<option value="{agent["persona"]["agent_id"]}">{agent["persona"]["name"]}</option>'
    
    # Build select HTML with proper escaping
    hx_get_url = f"/api/sessions/{session_id}/agents"
    return HTMLResponse(content=f"""
        <select
            id="participants-select"
            name="participants"
            multiple
            hx-get="{hx_get_url}"
            hx-trigger="agentAdded"
            hx-target="this"
            hx-swap="outerHTML"
            class="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-red-500"
        >
            {options_html}
        </select>
    """)


@router.get("/api/agents/{agent_id}")
async def get_agent(agent_id: str):
    """Get agent details."""
    agent_data = store.load_agent(agent_id)
    if not agent_data:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent_data


@router.put("/api/agents/{agent_id}")
async def update_agent(agent_id: str, agent_data: Dict[str, Any]):
    """Update agent."""
    existing = store.load_agent(agent_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Agent not found")

    # Merge updates
    existing.update(agent_data)
    store.save_agent(agent_id, existing)

    return {"agent_id": agent_id, "agent": existing}


@router.post("/api/sessions/{session_id}/assign-roles")
async def assign_roles(request: Request, session_id: str, traitor_count: Optional[int] = Form(None)):
    """Assign traitor roles randomly to agents in a session."""
    logger.info(f"Assigning roles for session {session_id} with traitor_count={traitor_count}")
    
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Load agents
    agents = []
    for agent_id in session.get("agents", []):
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))

    if not agents:
        raise HTTPException(status_code=400, detail="No agents in session")

    # Use config traitor count if not specified
    if traitor_count is None:
        traitor_count = session.get("config", {}).get("traitor_count", 2)

    # Assign roles
    persona_manager.assign_roles(agents, traitor_count)

    # Save updated agents
    for agent in agents:
        persona_manager.save_agent(agent)

    logger.info(f"Assigned {traitor_count} traitor roles in session {session_id}")
    
    # Return HTML for agents list
    agents_html = ""
    for agent in agents:
        role_badge = ""
        if agent.persona.role.value == 'traitor':
            role_badge = '<span class="bg-red-600 text-xs px-2 py-1 rounded">T</span>'
        elif agent.persona.role.value == 'faithful':
            role_badge = '<span class="bg-blue-600 text-xs px-2 py-1 rounded">F</span>'
        else:
            role_badge = '<span class="bg-gray-600 text-xs px-2 py-1 rounded">?</span>'
        
        status_badge = '<span class="bg-green-600 text-xs px-2 py-1 rounded">Alive</span>' if agent.is_alive else '<span class="bg-gray-600 text-xs px-2 py-1 rounded">Dead</span>'
        
        agents_html += f"""
            <div class="bg-gray-700 rounded p-3 hover:bg-gray-600 transition-colors">
                <div class="flex items-center justify-between">
                    <div>
                        <h4 class="font-semibold">{agent.persona.name}</h4>
                        <p class="text-sm text-gray-400">{agent.persona.demographics.occupation}</p>
                    </div>
                    <div class="flex items-center space-x-2">
                        {role_badge}
                        {status_badge}
                    </div>
                </div>
            </div>
        """
    
    return HTMLResponse(content=f'<div id="agents-list" class="space-y-3">{agents_html}</div>')


# ===== Conversation API =====

@router.post("/api/sessions/{session_id}/conversations")
async def start_conversation(
    session_id: str,
    conversation_type: str = Form(...),
    participants: List[str] = Form(...),
    initial_message: str = Form("")
):
    """Start a new conversation."""
    logger.info(f"Starting conversation in session {session_id}: type={conversation_type}, participants={participants}")
    logger.info(f"Session ID received: {session_id}")
    
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Get participants
    participant_ids = participants
    if not participant_ids:
        raise HTTPException(status_code=400, detail="No participants specified")

    # Load agents
    agents = []
    for agent_id in participant_ids:
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))

    if not agents:
        raise HTTPException(status_code=404, detail="No valid agents found")

    # Get conversation type
    conv_type_str = conversation_type
    try:
        conv_type = ConversationType(conv_type_str)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid conversation type: {conv_type_str}")

    # Start conversation
    conversation = await orchestrator.start_conversation(
        agents,
        conv_type,
        initial_message
    )

    # Save conversation
    orchestrator.save_conversation(conversation)

    # Add conversation to session
    if "conversations" not in session:
        session["conversations"] = []
    session["conversations"].append(conversation.conversation_id)
    store.save_session(session_id, session)

    logger.info(f"Conversation {conversation.conversation_id} started in session {session_id}")
    redirect_url = f"/conversations/{conversation.conversation_id}?session_id={session_id}"
    logger.info(f"Setting X-Redirect header to: {redirect_url}")
    
    response = JSONResponse(
        content={
            "conversation_id": conversation.conversation_id,
            "conversation": conversation.model_dump(mode='json')
        },
        headers={"X-Redirect": redirect_url}
    )
    return response


@router.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get conversation details."""
    conv_data = store.load_conversation(conversation_id)
    if not conv_data:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv_data


@router.post("/api/conversations/{conversation_id}/run")
async def run_conversation(
    request: Request,
    conversation_id: str,
    session_id: str = Form(""),
    rounds: int = Form(1),
    max_tokens: int = Form(512),
    temperature: float = Form(0.7)
):
    """Run a round-robin conversation."""
    logger.info(f"Running conversation {conversation_id}: rounds={rounds}, max_tokens={max_tokens}, temperature={temperature}")
    
    conv_data = store.load_conversation(conversation_id)
    if not conv_data:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = Conversation(**conv_data)

    # Load agents
    agents = []
    for agent_id in conversation.participants:
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))

    if not agents:
        raise HTTPException(status_code=404, detail="No valid agents found")

    # Get game state
    game_state = {}
    if session_id:
        session = store.load_session(session_id)
        if session:
            game_state = session.get("game_state", {})

    # Run conversation
    results = []
    async for message in orchestrator.run_round_robin(
        agents,
        conversation,
        rounds=rounds,
        game_state=game_state,
        max_tokens=max_tokens,
        temperature=temperature
    ):
        results.append(message)

    # Save updated conversation
    orchestrator.save_conversation(conversation)

    # Save updated agents (with new STM)
    for agent in agents:
        persona_manager.save_agent(agent)

    logger.info(f"Conversation {conversation_id} run completed with {len(results)} messages")
    
    # Return HTML for HTMX
    return templates.TemplateResponse(
        "conversation_messages.html",
        {
            "request": request,
            "results": results,
            "agents": agents
        }
    )


@router.post("/api/conversations/{conversation_id}/message")
async def add_conversation_message(
    conversation_id: str,
    speaker: str = Form("user"),
    content: str = Form("")
):
    """Add a user message to a conversation."""
    logger.info(f"Adding message to conversation {conversation_id}: speaker={speaker}")
    
    conv_data = store.load_conversation(conversation_id)
    if not conv_data:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = Conversation(**conv_data)

    # Add message
    message = {
        "speaker": speaker,
        "content": content,
        "timestamp": datetime.now().isoformat(),
        "conversation_id": conversation_id
    }
    conversation.messages.append(message)

    # Save conversation
    orchestrator.save_conversation(conversation)

    logger.info(f"Message added to conversation {conversation_id}")
    return {"status": "success", "message": message}


# ===== Memory API =====

@router.get("/api/agents/{agent_id}/memory")
async def get_agent_memory(agent_id: str):
    """Get agent's short-term memory as HTML for HTMX."""
    agent_data = store.load_agent(agent_id)
    if not agent_data:
        raise HTTPException(status_code=404, detail="Agent not found")

    stm = agent_data.get("stm", [])
    
    if not stm:
        return HTMLResponse(content='<p class="text-gray-500 italic">No memories yet.</p>')
    
    # Format memory entries
    memory_html = ""
    for i, memory in enumerate(reversed(stm[-10:])):  # Show last 10 memories, newest first
        speaker = memory.get("speaker", "Unknown")
        content = memory.get("content", "")
        timestamp = memory.get("timestamp", "")
        
        # Format timestamp
        if timestamp:
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(timestamp)
                timestamp = dt.strftime("%H:%M")
            except:
                pass
        
        memory_html += f"""
            <div class="bg-gray-800 rounded p-2 mb-2 border-l-2 border-blue-500">
                <div class="flex justify-between items-start mb-1">
                    <span class="font-semibold text-blue-400">{speaker}</span>
                    <span class="text-gray-500 text-xs">{timestamp}</span>
                </div>
                <p class="text-gray-300 break-words">{content}</p>
            </div>
        """
    
    # Add message count indicator
    count = len(stm)
    if count > 10:
        memory_html += f'<p class="text-xs text-gray-500 text-center mt-2">Showing 10 of {count} memories</p>'
    
    return HTMLResponse(content=memory_html)


@router.delete("/api/agents/{agent_id}/memory")
async def clear_agent_memory(agent_id: str):
    """Clear agent's short-term memory."""
    agent_data = store.load_agent(agent_id)
    if not agent_data:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent_data["stm"] = []
    store.save_agent(agent_id, agent_data)

    return {"status": "success", "message": "Memory cleared"}


# ===== Voting API =====

@router.post("/api/sessions/{session_id}/vote")
async def start_voting(session_id: str, max_tokens: int = Form(512), temperature: float = Form(0.7)):
    """Start voting phase for a session.
    
    Args:
        session_id: Session ID
        max_tokens: Maximum tokens for LLM responses
        temperature: Sampling temperature
        
    Returns:
        Voting results with banishment
    """
    logger.info(f"Starting voting for session {session_id}")
    
    # Load session
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Load agents
    agents = []
    for agent_id in session.get("agents", []):
        agent_data = store.load_agent(agent_id)
        if agent_data:
            agents.append(Agent(**agent_data))
    
    if not agents:
        raise HTTPException(status_code=400, detail="No agents in session")
    
    # Filter for alive agents
    alive_agents = [a for a in agents if a.is_alive]
    if len(alive_agents) < 2:
        raise HTTPException(status_code=400, detail="At least 2 alive agents required for voting")
    
    # Get game state
    game_state = session.get("game_state", {})
    day = game_state.get("day", 1)
    
    # Collect private ballots
    votes = await voting_system.collect_private_ballots(
        agents=agents,
        day=day,
        game_state=game_state,
        max_tokens=max_tokens,
        temperature=temperature
    )
    
    if not votes:
        raise HTTPException(status_code=500, detail="Failed to collect votes")
    
    # Reveal votes
    vote_reveals = voting_system.reveal_votes(votes, agents)
    
    # Tally votes
    banished_id = voting_system.tally_votes(votes)
    
    # Execute banishment
    banishment_result = None
    if banished_id:
        banishment_result = voting_system.execute_banishment(
            target_id=banished_id,
            agents=agents,
            session_id=session_id
        )
        
        # Save updated agents
        for agent in agents:
            persona_manager.save_agent(agent)
    
    # Get vote summary
    summary = voting_system.get_vote_summary(votes, agents)
    
    logger.info(f"Voting complete for session {session_id}: {len(votes)} votes cast")
    
    return JSONResponse(content={
        "votes": [vote.model_dump() for vote in votes],
        "vote_reveals": vote_reveals,
        "banishment": banishment_result,
        "summary": summary
    })


@router.get("/api/sessions/{session_id}/votes")
async def get_session_votes(session_id: str):
    """Get all votes for a session.
    
    Args:
        session_id: Session ID
        
    Returns:
        List of votes grouped by day
    """
    session = store.load_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Get current day
    day = session.get("game_state", {}).get("day", 1)
    
    # Get votes from SQLite
    from src.storage.sqlite_store import SQLiteStore
    sqlite_store = SQLiteStore()
    votes = sqlite_store.get_votes_by_day(day)
    
    return {"day": day, "votes": votes}


# ===== Health Check =====

@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}
