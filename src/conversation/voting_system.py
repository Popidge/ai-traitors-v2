"""Voting system for banishment phase."""

import json
import random
from typing import List, Dict, Any, Optional
from datetime import datetime
from src.models.agent import Agent
from src.models.vote import Vote
from src.llm.openrouter_client import OpenRouterClient
from src.llm.prompts import build_voting_prompt
from src.storage.sqlite_store import SQLiteStore
from src.storage.json_store import JSONStore
from src.agents.memory_manager import MemoryManager


class VotingSystem:
    """Manages voting and banishment mechanics."""
    
    def __init__(
        self,
        llm_client: Optional[OpenRouterClient] = None,
        memory_manager: Optional[MemoryManager] = None,
        sqlite_store: Optional[SQLiteStore] = None,
        json_store: Optional[JSONStore] = None
    ):
        """Initialize voting system.
        
        Args:
            llm_client: LLM client for generating vote reasoning
            memory_manager: Memory manager for accessing agent memories
            sqlite_store: SQLite store for persisting votes
            json_store: JSON store for updating agent status
        """
        self.llm_client = llm_client or OpenRouterClient()
        self.memory_manager = memory_manager or MemoryManager()
        self.sqlite_store = sqlite_store or SQLiteStore()
        self.json_store = json_store or JSONStore()
    
    async def collect_private_ballots(
        self,
        agents: List[Agent],
        day: int,
        game_state: Dict[str, Any],
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> List[Vote]:
        """Collect private ballots from all alive agents.
        
        Args:
            agents: List of all agents
            day: Current game day
            game_state: Current game state
            max_tokens: Maximum tokens for LLM responses
            temperature: Sampling temperature
            
        Returns:
            List of votes cast by alive agents
        """
        # Filter for alive agents only
        alive_agents = [a for a in agents if a.is_alive]
        
        if not alive_agents:
            return []
        
        votes = []
        
        for agent in alive_agents:
            # Build voting prompt
            prompt = build_voting_prompt(
                agent=agent,
                game_state=game_state,
                memory_manager=self.memory_manager
            )
            
            # Get vote from LLM
            response = await self.llm_client.generate_with_context(
                prompt,
                [],
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            # Parse LLM response to extract target and reasoning
            vote_data = self._parse_vote_response(response, agent, alive_agents)
            
            # Create vote
            vote = Vote(
                day_number=day,
                voter_id=agent.persona.agent_id,
                target_id=vote_data["target_id"],
                reasoning=vote_data["reasoning"]
            )
            
            votes.append(vote)
            
            # Store vote in SQLite
            self.sqlite_store.store_vote(
                vote_id=vote.vote_id,
                day_number=day,
                voter_id=vote.voter_id,
                target_id=vote.target_id,
                reasoning=vote.reasoning
            )
        
        return votes
    
    def _parse_vote_response(
        self,
        response: str,
        voter: Agent,
        eligible_targets: List[Agent]
    ) -> Dict[str, str]:
        """Parse LLM response to extract vote target and reasoning.
        
        Args:
            response: LLM response string
            voter: Agent who voted
            eligible_targets: List of agents that can be voted for
            
        Returns:
            Dict with target_id and reasoning
        """
        # Try to parse as JSON
        try:
            parsed = json.loads(response)
            target_name = parsed.get("target_name", "")
            reasoning = parsed.get("reasoning", "")
        except json.JSONDecodeError:
            # Fallback: extract from text
            target_name = ""
            reasoning = response
            
            # Try to find a name in the response
            for agent in eligible_targets:
                if agent.persona.name.lower() in response.lower():
                    target_name = agent.persona.name
                    break
        
        # Find target ID by name
        target_id = voter.persona.agent_id  # Default: vote for self (invalid but safe)
        for agent in eligible_targets:
            if agent.persona.name == target_name and agent.persona.agent_id != voter.persona.agent_id:
                target_id = agent.persona.agent_id
                break
        
        # If no valid target found, pick random eligible target
        if target_id == voter.persona.agent_id:
            other_agents = [a for a in eligible_targets if a.persona.agent_id != voter.persona.agent_id]
            if other_agents:
                target_id = random.choice(other_agents).persona.agent_id
                reasoning = f"Random selection: {reasoning}"
        
        return {
            "target_id": target_id,
            "reasoning": reasoning
        }
    
    def reveal_votes(self, votes: List[Vote], agents: List[Agent]) -> List[Dict[str, Any]]:
        """Reveal votes in round-robin fashion.
        
        Args:
            votes: List of votes to reveal
            agents: List of all agents (for name mapping)
            
        Returns:
            List of vote reveal messages in order
        """
        # Create agent ID to name mapping
        agent_names = {a.persona.agent_id: a.persona.name for a in agents}
        
        reveals = []
        
        for vote in votes:
            voter_name = agent_names.get(vote.voter_id, vote.voter_id)
            target_name = agent_names.get(vote.target_id, vote.target_id)
            
            reveal = {
                "type": "vote_reveal",
                "voter_id": vote.voter_id,
                "voter_name": voter_name,
                "target_id": vote.target_id,
                "target_name": target_name,
                "reasoning": vote.reasoning,
                "timestamp": vote.timestamp.isoformat() if isinstance(vote.timestamp, datetime) else str(vote.timestamp)
            }
            
            reveals.append(reveal)
        
        return reveals
    
    def tally_votes(self, votes: List[Vote]) -> Optional[str]:
        """Tally votes to determine banishment target.
        
        Args:
            votes: List of votes to tally
            
        Returns:
            Agent ID to banish, or None if no majority
        """
        if not votes:
            return None
        
        # Count votes for each target
        vote_counts: Dict[str, int] = {}
        for vote in votes:
            target_id = vote.target_id
            vote_counts[target_id] = vote_counts.get(target_id, 0) + 1
        
        # Find the target with most votes
        if not vote_counts:
            return None
        
        max_votes = max(vote_counts.values())
        targets_with_max = [target_id for target_id, count in vote_counts.items() if count == max_votes]
        
        # Check for tie
        if len(targets_with_max) > 1:
            # Random tie-breaker
            return random.choice(targets_with_max)
        
        # Return the target with majority
        return targets_with_max[0]
    
    def execute_banishment(
        self,
        target_id: str,
        agents: List[Agent],
        session_id: str
    ) -> Dict[str, Any]:
        """Execute banishment of target agent.
        
        Args:
            target_id: ID of agent to banish
            agents: List of all agents
            session_id: Session ID for updating session data
            
        Returns:
            Dict with banishment result
        """
        # Find target agent
        target_agent = None
        for agent in agents:
            if agent.persona.agent_id == target_id:
                target_agent = agent
                break
        
        if not target_agent:
            return {
                "success": False,
                "message": f"Agent {target_id} not found"
            }
        
        # Mark as dead
        target_agent.is_alive = False
        
        # Save updated agent
        self.json_store.save_agent(target_id, target_agent.model_dump(mode='json'))
        
        # Update session
        session = self.json_store.load_session(session_id)
        if session:
            # Remove from alive_agents list
            if target_id in session.get("game_state", {}).get("alive_agents", []):
                session["game_state"]["alive_agents"].remove(target_id)
            
            # Record banishment
            session["game_state"]["banished_yesterday"] = {
                "agent_id": target_id,
                "agent_name": target_agent.persona.name,
                "role": target_agent.persona.role.value
            }
            
            self.json_store.save_session(session_id, session)
        
        return {
            "success": True,
            "agent_id": target_id,
            "agent_name": target_agent.persona.name,
            "role": target_agent.persona.role.value,
            "message": f"{target_agent.persona.name} has been banished"
        }
    
    def get_vote_summary(self, votes: List[Vote], agents: List[Agent]) -> Dict[str, Any]:
        """Generate summary of voting results.
        
        Args:
            votes: List of votes
            agents: List of all agents (for name mapping)
            
        Returns:
            Summary dict with vote counts and results
        """
        # Create agent ID to name mapping
        agent_names = {a.persona.agent_id: a.persona.name for a in agents}
        
        # Count votes
        vote_counts: Dict[str, int] = {}
        for vote in votes:
            target_id = vote.target_id
            vote_counts[target_id] = vote_counts.get(target_id, 0) + 1
        
        # Format summary
        summary = {
            "total_votes": len(votes),
            "vote_breakdown": [
                {
                    "agent_id": target_id,
                    "agent_name": agent_names.get(target_id, target_id),
                    "vote_count": count
                }
                for target_id, count in vote_counts.items()
            ],
            "banished_agent": None
        }
        
        # Determine banished agent
        banished_id = self.tally_votes(votes)
        if banished_id:
            summary["banished_agent"] = {
                "agent_id": banished_id,
                "agent_name": agent_names.get(banished_id, banished_id)
            }
        
        return summary
