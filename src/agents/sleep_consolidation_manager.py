"""Sleep consolidation manager for processing agent memories."""

import asyncio
import json
import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from src.models.agent import Agent
from src.models.memory import EpisodicMemory, SemanticMemory
from src.agents.memory_manager import MemoryManager
from src.agents.episodic_memory_manager import EpisodicMemoryManager
from src.agents.semantic_memory_manager import SemanticMemoryManager
from src.llm.embedding_client import EmbeddingClient
from src.llm.openrouter_client import OpenRouterClient
from src.llm.prompts import (
    build_extract_events_prompt,
    build_summarize_event_prompt,
    build_reflect_evolve_prompt
)
from src.config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SleepConsolidationManager:
    """Manager for sleep consolidation process.

    Coordinates the entire sleep consolidation pipeline:
    1. Extract salient events from STM
    2. Generate personality-aware summaries
    3. Create episodic memories with embeddings
    4. Run Reflect-Evolve (every 2 days)
    5. Clear STM
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager] = None,
        episodic_manager: Optional[EpisodicMemoryManager] = None,
        semantic_manager: Optional[SemanticMemoryManager] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        llm_client: Optional[OpenRouterClient] = None,
        reflect_evolve_interval: int = 2,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        min_importance: float = 0.5
    ):
        """Initialize sleep consolidation manager.

        Args:
            memory_manager: Memory manager for STM operations
            episodic_manager: Episodic memory manager for storage
            semantic_manager: Semantic memory manager for belief updates
            embedding_client: Embedding client for generating embeddings
            llm_client: LLM client for generating text
            reflect_evolve_interval: Days between Reflect-Evolve runs (default: 2)
            max_retries: Maximum retry attempts for failed operations
            retry_delay: Delay between retries in seconds
            min_importance: Minimum importance score to create memory
        """
        self.memory_manager = memory_manager or MemoryManager()
        self.episodic_manager = episodic_manager or EpisodicMemoryManager()
        self.semantic_manager = semantic_manager or SemanticMemoryManager()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.llm_client = llm_client or OpenRouterClient()
        
        self.reflect_evolve_interval = reflect_evolve_interval
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.min_importance = min_importance

    async def extract_salient_events(
        self,
        stm: List[Dict[str, Any]],
        persona
    ) -> List[Dict[str, Any]]:
        """Extract salient events from STM using LLM.

        Args:
            stm: Short-term memory messages
            persona: Agent's persona

        Returns:
            List of salient event dictionaries

        Raises:
            ValueError: If LLM response is invalid
            Exception: If LLM API call fails after retries
        """
        if not stm:
            logger.info(f"No STM to extract events from for agent {persona.agent_id}")
            return []

        # Build prompt
        prompt = build_extract_events_prompt(stm, persona)
        
        # Call LLM with retry logic
        for attempt in range(self.max_retries):
            try:
                response = await self.llm_client.generate(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                    temperature=0.7
                )
                
                # Parse JSON response
                try:
                    data = json.loads(response)
                    events = data.get("events", [])
                    
                    # Filter by importance
                    events = [
                        event for event in events
                        if event.get("importance", 0) >= self.min_importance
                    ]
                    
                    logger.info(
                        f"Extracted {len(events)} salient events from STM "
                        f"for agent {persona.agent_id}"
                    )
                    return events
                    
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Failed to parse LLM response as JSON (attempt {attempt + 1}/{self.max_retries}): {e}"
                    )
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                    else:
                        raise ValueError(f"Invalid JSON response from LLM: {response}")
                        
            except Exception as e:
                logger.warning(
                    f"LLM API call failed (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                else:
                    raise Exception(f"Failed to extract salient events after {self.max_retries} attempts: {e}")
        
        return []

    async def summarize_event(
        self,
        event: Dict[str, Any],
        persona
    ) -> Dict[str, Any]:
        """Generate personality-aware summary of an event.

        Args:
            event: Event dictionary from extract_salient_events
            persona: Agent's persona

        Returns:
            Dictionary with summary, emotional_valence, and suspicion_delta

        Raises:
            ValueError: If LLM response is invalid
            Exception: If LLM API call fails after retries
        """
        # Build prompt
        prompt = build_summarize_event_prompt(event, persona)
        
        # Call LLM with retry logic
        for attempt in range(self.max_retries):
            try:
                response = await self.llm_client.generate(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                    temperature=0.7
                )
                
                # Parse JSON response
                try:
                    data = json.loads(response)
                    
                    # Validate required fields
                    if "summary" not in data:
                        raise ValueError("Missing 'summary' field in LLM response")
                    
                    # Set default values if not provided
                    if "emotional_valence" not in data:
                        data["emotional_valence"] = 0.0
                    if "suspicion_delta" not in data:
                        data["suspicion_delta"] = {}
                    
                    logger.info(
                        f"Generated summary for event '{event.get('description', 'unknown')[:50]}...' "
                        f"for agent {persona.agent_id}"
                    )
                    return data
                    
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Failed to parse LLM response as JSON (attempt {attempt + 1}/{self.max_retries}): {e}"
                    )
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                    else:
                        # Fallback to simple summary
                        logger.warning(
                            f"Using fallback summary for agent {persona.agent_id}"
                        )
                        return {
                            "summary": event.get("description", ""),
                            "emotional_valence": 0.0,
                            "suspicion_delta": {}
                        }
                        
            except Exception as e:
                logger.warning(
                    f"LLM API call failed (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                else:
                    # Fallback to simple summary
                    logger.warning(
                        f"Using fallback summary for agent {persona.agent_id}"
                    )
                    return {
                        "summary": event.get("description", ""),
                        "emotional_valence": 0.0,
                        "suspicion_delta": {}
                    }
        
        return {
            "summary": event.get("description", ""),
            "emotional_valence": 0.0,
            "suspicion_delta": {}
        }

    async def reflect_evolve(
        self,
        agent: Agent,
        recent_episodes: List[EpisodicMemory]
    ) -> SemanticMemory:
        """Update semantic memory based on recent experiences.

        Runs Reflect-Evolve process to evolve agent's beliefs,
        personality, and strategic insights.

        Args:
            agent: Agent object with persona
            recent_episodes: Recent episodic memories (last 3 days)

        Returns:
            Updated SemanticMemory object

        Raises:
            ValueError: If LLM response is invalid
            Exception: If LLM API call fails after retries
        """
        # Load current semantic memory
        semantic = self.semantic_manager.load_semantic_memory(agent.persona.agent_id)
        
        # Track if we're creating new semantic memory
        newly_created = semantic is None
        if semantic is None:
            # Initialize semantic memory if doesn't exist
            logger.info(
                f"Initializing semantic memory for agent {agent.persona.agent_id}"
            )
            semantic = SemanticMemory(
                agent_id=agent.persona.agent_id,
                core_beliefs={},
                personality_drift={},
                strategic_insights=[],
                last_updated=0
            )
            # Save initialized semantic memory
            self.semantic_manager.save_semantic_memory(semantic)
        
        # Build prompt
        prompt = build_reflect_evolve_prompt(semantic, recent_episodes, agent.persona)
        
        # Call LLM with retry logic
        for attempt in range(self.max_retries):
            try:
                response = await self.llm_client.generate(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=2048,
                    temperature=0.7
                )
                
                # Parse JSON response
                try:
                    data = json.loads(response)
                    
                    # Update core beliefs
                    if "updated_beliefs" in data:
                        semantic = self.semantic_manager.update_beliefs(
                            agent.persona.agent_id,
                            data["updated_beliefs"]
                        )
                    
                    # Record personality drift
                    if "personality_drift" in data:
                        for drift in data["personality_drift"]:
                            self.semantic_manager.record_personality_drift(
                                agent.persona.agent_id,
                                axis=drift["axis"],
                                value=drift["value"],
                                trigger=drift["trigger"],
                                day=semantic.last_updated + 1
                            )
                    
                    # Add strategic insights
                    if "strategic_insights" in data:
                        for insight in data["strategic_insights"]:
                            self.semantic_manager.add_strategic_insight(
                                agent.persona.agent_id,
                                insight
                            )
                    
                    # Reload semantic memory to get all updates
                    # Only reload if we didn't just create it
                    if not newly_created:
                        semantic = self.semantic_manager.load_semantic_memory(agent.persona.agent_id)
                            
                    logger.info(
                        f"Completed Reflect-Evolve for agent {agent.persona.agent_id}: "
                        f"{len(data.get('strategic_insights', []))} new insights"
                    )
                    return semantic
                    
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Failed to parse LLM response as JSON (attempt {attempt + 1}/{self.max_retries}): {e}"
                    )
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                    else:
                        raise ValueError(f"Invalid JSON response from LLM: {response}")
                        
            except Exception as e:
                logger.warning(
                    f"LLM API call failed (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                else:
                    raise Exception(f"Failed to reflect-evolve after {self.max_retries} attempts: {e}")
        
        return semantic

    async def consolidate_sleep(
        self,
        agent: Agent,
        day: int
    ) -> Dict[str, Any]:
        """Execute full sleep consolidation pipeline.

        Args:
            agent: Agent object with persona and STM
            day: Current day number

        Returns:
            Consolidation result dictionary with:
                - agent_id: Agent ID
                - day: Day number
                - events_extracted: Number of salient events extracted
                - memories_created: Number of episodic memories created
                - semantic_updated: Whether semantic memory was updated
                - stm_cleared: Whether STM was cleared
                - error: Error message if consolidation failed
        """
        agent_id = agent.persona.agent_id
        logger.info(f"Starting sleep consolidation for agent {agent_id} on day {day}")
        
        result = {
            "agent_id": agent_id,
            "day": day,
            "events_extracted": 0,
            "memories_created": 0,
            "semantic_updated": False,
            "stm_cleared": False,
            "error": None
        }
        
        try:
            # Step 1: Get STM from agent
            stm = agent.stm
            if not stm:
                logger.info(f"Empty STM for agent {agent_id}, skipping consolidation")
                # Clear STM even if empty
                agent.stm = []
                result["stm_cleared"] = True
                return result
            
            # Step 2: Extract salient events
            logger.info(f"Extracting salient events from STM for agent {agent_id}")
            events = await self.extract_salient_events(stm, agent.persona)
            result["events_extracted"] = len(events)
            
            if not events:
                logger.info(f"No salient events found for agent {agent_id}")
                # Still clear STM even if no events
                agent.stm = []
                result["stm_cleared"] = True
                return result
            
            # Step 3: For each event, create episodic memory
            logger.info(f"Creating episodic memories for agent {agent_id}")
            memories_created = 0
            
            for event in events:
                try:
                    # Generate personality-aware summary
                    summary_data = await self.summarize_event(event, agent.persona)
                    
                    # Create episodic memory
                    memory = EpisodicMemory(
                        agent_id=agent_id,
                        day_number=day,
                        memory_type=event.get("type", "conversation"),
                        summary=summary_data["summary"],
                        participants=event.get("participants", []),
                        emotional_valence=summary_data.get("emotional_valence"),
                        suspicion_delta=summary_data.get("suspicion_delta"),
                        embedding=None  # Will be generated in store_memory
                    )
                    
                    # Store with embedding generation
                    await self.episodic_manager.store_memory(
                        memory,
                        generate_embedding=True
                    )
                    
                    memories_created += 1
                    
                except Exception as e:
                    logger.error(
                        f"Failed to create episodic memory for event '{event.get('description', 'unknown')[:50]}...': {e}"
                    )
                    # Continue with next event
            
            result["memories_created"] = memories_created
            logger.info(f"Created {memories_created} episodic memories for agent {agent_id}")
            
            # Step 4: Run Reflect-Evolve if day is even
            if day % self.reflect_evolve_interval == 0:
                logger.info(f"Running Reflect-Evolve for agent {agent_id} (day {day})")
                try:
                    # Retrieve recent episodic memories (last 3 days)
                    min_day = max(1, day - 2)
                    recent_memories = []
                    for d in range(min_day, day + 1):
                        day_memories = self.episodic_manager.get_memories_by_day(agent_id, d)
                        recent_memories.extend([
                            EpisodicMemory(**mem) for mem in day_memories
                        ])
                    
                    # Run Reflect-Evolve
                    await self.reflect_evolve(agent, recent_memories)
                    result["semantic_updated"] = True
                    
                except Exception as e:
                    logger.error(
                        f"Failed to run Reflect-Evolve for agent {agent_id}: {e}"
                    )
                    # Don't fail entire consolidation if Reflect-Evolve fails
                    result["semantic_updated"] = False
            
            # Step 5: Clear STM
            logger.info(f"Clearing STM for agent {agent_id}")
            agent.stm = []
            result["stm_cleared"] = True
            
            logger.info(
                f"Successfully completed sleep consolidation for agent {agent_id}: "
                f"{result['events_extracted']} events, {result['memories_created']} memories, "
                f"semantic_updated={result['semantic_updated']}"
            )
            
        except Exception as e:
            logger.error(f"Failed to consolidate sleep for agent {agent_id}: {e}")
            result["error"] = str(e)
            # Don't clear STM if consolidation failed
            result["stm_cleared"] = False
        
        return result

    async def consolidate_sleep_batch(
        self,
        agents: List[Agent],
        day: int
    ) -> List[Dict[str, Any]]:
        """Consolidate sleep for multiple agents concurrently.

        Args:
            agents: List of Agent objects
            day: Current day number

        Returns:
            List of consolidation result dictionaries
        """
        logger.info(f"Starting batch sleep consolidation for {len(agents)} agents on day {day}")
        
        # Consolidate all agents concurrently
        tasks = [
            self.consolidate_sleep(agent, day)
            for agent in agents
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        consolidated_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(
                    f"Exception during consolidation for agent {agents[i].persona.agent_id}: {result}"
                )
                consolidated_results.append({
                    "agent_id": agents[i].persona.agent_id,
                    "day": day,
                    "events_extracted": 0,
                    "memories_created": 0,
                    "semantic_updated": False,
                    "stm_cleared": False,
                    "error": str(result)
                })
            else:
                consolidated_results.append(result)
        
        # Log summary
        successful = sum(1 for r in consolidated_results if r["error"] is None)
        logger.info(
            f"Batch consolidation complete: {successful}/{len(agents)} successful"
        )
        
        return consolidated_results
