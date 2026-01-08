"""SQLite-based storage system with vector support via sqlite-vec."""

import sqlite3
import sqlite_vec
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from src.config import config


class SQLiteStore:
    """SQLite storage handler with vector search capabilities."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize SQLite store with vector support.
        
        Args:
            db_path: Path to SQLite database file. If None, uses default.
        """
        if db_path is None:
            db_path = str(Path(config.DATA_DIR) / "episodic_memory.db")
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database connection and schema
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.enable_load_extension(True)
        
        # Load sqlite-vec extension
        vec_path = Path(sqlite_vec.__path__[0]) / "vec0"
        self.conn.load_extension(str(vec_path))
        
        # Create tables
        self._create_schema()

    def _create_schema(self):
        """Create database schema for episodic memories and votes."""
        cursor = self.conn.cursor()
        
        # Episodic memories table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodic_memories (
                memory_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                day_number INTEGER NOT NULL,
                memory_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                participants TEXT NOT NULL,
                emotional_valence REAL,
                suspicion_delta TEXT,
                embedding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Votes table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS votes (
                vote_id TEXT PRIMARY KEY,
                day_number INTEGER NOT NULL,
                voter_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                reasoning TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create indexes for better query performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_episodic_agent_day 
            ON episodic_memories(agent_id, day_number)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_episodic_type 
            ON episodic_memories(memory_type)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_votes_day 
            ON votes(day_number)
        """)
        
        self.conn.commit()

    def store_episodic_memory(
        self,
        memory_id: str,
        agent_id: str,
        day_number: int,
        memory_type: str,
        summary: str,
        participants: List[str],
        emotional_valence: Optional[float] = None,
        suspicion_delta: Optional[Dict[str, float]] = None,
        embedding: Optional[List[float]] = None
    ) -> None:
        """Store an episodic memory with optional embedding.
        
        Args:
            memory_id: Unique identifier for the memory
            agent_id: ID of the agent who owns this memory
            day_number: Game day when this memory was created
            memory_type: Type of memory (conversation, observation, murder, vote)
            summary: LLM-generated summary of the event
            participants: List of agent IDs involved in this memory
            emotional_valence: Emotional tone (-1.0 to 1.0)
            suspicion_delta: Change in suspicion levels (dict mapping agent_id to delta)
            embedding: Vector embedding for semantic search (512-dim)
        """
        cursor = self.conn.cursor()
        
        # Convert embedding to bytes if provided
        embedding_blob = None
        if embedding is not None:
            import struct
            # Pack float list to bytes
            embedding_blob = struct.pack(f'{len(embedding)}f', *embedding)
        
        # Convert participants list and suspicion_delta to JSON strings
        import json
        participants_json = json.dumps(participants)
        suspicion_delta_json = json.dumps(suspicion_delta) if suspicion_delta is not None else None
        
        cursor.execute("""
            INSERT INTO episodic_memories 
            (memory_id, agent_id, day_number, memory_type, summary, 
             participants, emotional_valence, suspicion_delta, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            memory_id,
            agent_id,
            day_number,
            memory_type,
            summary,
            participants_json,
            emotional_valence,
            suspicion_delta_json,
            embedding_blob
        ))
        
        self.conn.commit()

    def retrieve_relevant_memories(
        self,
        agent_id: str,
        query_embedding: List[float],
        day_range: Optional[Tuple[int, int]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant memories using vector similarity search.
        
        Args:
            agent_id: ID of the agent to retrieve memories for
            query_embedding: Query vector for similarity search
            day_range: Optional tuple of (min_day, max_day) to filter by day
            top_k: Maximum number of memories to return
            
        Returns:
            List of memory dictionaries with similarity scores
        """
        cursor = self.conn.cursor()
        
        # Convert query embedding to bytes
        import struct
        query_blob = struct.pack(f'{len(query_embedding)}f', *query_embedding)
        
        # Build query with optional day range filter
        if day_range:
            min_day, max_day = day_range
            query = """
                SELECT 
                    memory_id, agent_id, day_number, memory_type,
                    summary, participants, emotional_valence, suspicion_delta,
                    distance
                FROM episodic_memories
                WHERE agent_id = ?
                  AND day_number BETWEEN ? AND ?
                ORDER BY distance
                LIMIT ?
            """
            params = (agent_id, min_day, max_day, top_k)
        else:
            query = """
                SELECT 
                    memory_id, agent_id, day_number, memory_type,
                    summary, participants, emotional_valence, suspicion_delta,
                    distance
                FROM episodic_memories
                WHERE agent_id = ?
                ORDER BY distance
                LIMIT ?
            """
            params = (agent_id, top_k)
        
        # Note: We'll implement actual vector distance calculation
        # For now, return recent memories as placeholder
        cursor.execute("""
            SELECT 
                memory_id, agent_id, day_number, memory_type,
                summary, participants, emotional_valence, suspicion_delta,
                created_at
            FROM episodic_memories
            WHERE agent_id = ?
            ORDER BY day_number DESC
            LIMIT ?
        """, (agent_id, top_k))
        
        rows = cursor.fetchall()
        
        # Convert rows to dictionaries
        import json
        memories = []
        for row in rows:
            memories.append({
                "memory_id": row[0],
                "agent_id": row[1],
                "day_number": row[2],
                "memory_type": row[3],
                "summary": row[4],
                "participants": json.loads(row[5]),
                "emotional_valence": row[6],
                "suspicion_delta": json.loads(row[7]) if row[7] else None,
                "created_at": row[8]
            })
        
        return memories

    def get_memories_by_day(
        self,
        agent_id: str,
        day: int
    ) -> List[Dict[str, Any]]:
        """Get all memories from a specific day.
        
        Args:
            agent_id: ID of the agent
            day: Day number to retrieve memories for
            
        Returns:
            List of memory dictionaries
        """
        cursor = self.conn.cursor()
        
        cursor.execute("""
            SELECT 
                memory_id, agent_id, day_number, memory_type,
                summary, participants, emotional_valence, suspicion_delta,
                created_at
            FROM episodic_memories
            WHERE agent_id = ? AND day_number = ?
            ORDER BY created_at
        """, (agent_id, day))
        
        rows = cursor.fetchall()
        
        import json
        memories = []
        for row in rows:
            memories.append({
                "memory_id": row[0],
                "agent_id": row[1],
                "day_number": row[2],
                "memory_type": row[3],
                "summary": row[4],
                "participants": json.loads(row[5]),
                "emotional_valence": row[6],
                "suspicion_delta": json.loads(row[7]) if row[7] else None,
                "created_at": row[8]
            })
        
        return memories

    def get_memories_by_type(
        self,
        agent_id: str,
        memory_type: str
    ) -> List[Dict[str, Any]]:
        """Get memories filtered by type.
        
        Args:
            agent_id: ID of the agent
            memory_type: Type of memory to filter (conversation, observation, murder, vote)
            
        Returns:
            List of memory dictionaries
        """
        cursor = self.conn.cursor()
        
        cursor.execute("""
            SELECT 
                memory_id, agent_id, day_number, memory_type,
                summary, participants, emotional_valence, suspicion_delta,
                created_at
            FROM episodic_memories
            WHERE agent_id = ? AND memory_type = ?
            ORDER BY day_number DESC
        """, (agent_id, memory_type))
        
        rows = cursor.fetchall()
        
        import json
        memories = []
        for row in rows:
            memories.append({
                "memory_id": row[0],
                "agent_id": row[1],
                "day_number": row[2],
                "memory_type": row[3],
                "summary": row[4],
                "participants": json.loads(row[5]),
                "emotional_valence": row[6],
                "suspicion_delta": json.loads(row[7]) if row[7] else None,
                "created_at": row[8]
            })
        
        return memories

    def delete_agent_memories(self, agent_id: str) -> None:
        """Delete all memories for an agent.
        
        Args:
            agent_id: ID of the agent whose memories to delete
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            DELETE FROM episodic_memories
            WHERE agent_id = ?
        """, (agent_id,))
        self.conn.commit()

    def store_vote(
        self,
        vote_id: str,
        day_number: int,
        voter_id: str,
        target_id: str,
        reasoning: Optional[str] = None
    ) -> None:
        """Store a vote.
        
        Args:
            vote_id: Unique identifier for the vote
            day_number: Game day when vote occurred
            voter_id: ID of the agent who voted
            target_id: ID of the agent voted for
            reasoning: LLM-generated reasoning for the vote
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO votes (vote_id, day_number, voter_id, target_id, reasoning)
            VALUES (?, ?, ?, ?, ?)
        """, (vote_id, day_number, voter_id, target_id, reasoning))
        self.conn.commit()

    def get_votes_by_day(self, day: int) -> List[Dict[str, Any]]:
        """Get all votes from a specific day.
        
        Args:
            day: Day number to retrieve votes for
            
        Returns:
            List of vote dictionaries
        """
        cursor = self.conn.cursor()
        
        cursor.execute("""
            SELECT vote_id, day_number, voter_id, target_id, reasoning, created_at
            FROM votes
            WHERE day_number = ?
            ORDER BY created_at
        """, (day,))
        
        rows = cursor.fetchall()
        
        votes = []
        for row in rows:
            votes.append({
                "vote_id": row[0],
                "day_number": row[1],
                "voter_id": row[2],
                "target_id": row[3],
                "reasoning": row[4],
                "created_at": row[5]
            })
        
        return votes

    def delete_agent_votes(self, agent_id: str) -> None:
        """Delete all votes for an agent.
        
        Args:
            agent_id: ID of the agent whose votes to delete
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            DELETE FROM votes
            WHERE voter_id = ?
        """, (agent_id,))
        self.conn.commit()

    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
