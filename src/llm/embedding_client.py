"""OpenRouter embedding client for generating text embeddings."""

import httpx
from typing import List, Optional
from src.config import config


class EmbeddingClient:
    """Client for generating embeddings via OpenRouter API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimensions: int = 512
    ):
        """Initialize embedding client.
        
        Args:
            api_key: OpenRouter API key. Uses config default if None.
            model: Model to use for embeddings. Uses config default if None.
            dimensions: Embedding dimensions (default: 512 for qwen3-embedding-8b)
        """
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model or "qwen/qwen3-embedding-8b"
        self.dimensions = dimensions
        self.base_url = config.OPENROUTER_BASE_URL

    async def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text.
        
        Args:
            text: Text to generate embedding for
            
        Returns:
            List of floats representing the embedding vector
            
        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the API response is invalid
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "AI Traitors"
        }

        payload = {
            "model": self.model,
            "input": text
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            # Extract embedding from response
            if "data" not in data or not data["data"]:
                raise ValueError(f"Invalid API response: {data}")
            
            embedding = data["data"][0]["embedding"]
            
            # Validate embedding dimensions
            if len(embedding) != self.dimensions:
                raise ValueError(
                    f"Expected {self.dimensions} dimensions, got {len(embedding)}"
                )
            
            return embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts in a single batch.
        
        Args:
            texts: List of texts to generate embeddings for
            
        Returns:
            List of embedding vectors
            
        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the API response is invalid or texts are empty
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        # Filter out empty texts
        valid_texts = [text for text in texts if text and text.strip()]
        if not valid_texts:
            raise ValueError("All texts are empty")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "AI Traitors"
        }

        payload = {
            "model": self.model,
            "input": valid_texts
        }

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            # Extract embeddings from response
            if "data" not in data or not data["data"]:
                raise ValueError(f"Invalid API response: {data}")
            
            embeddings = [item["embedding"] for item in data["data"]]
            
            # Validate all embeddings have correct dimensions
            for i, embedding in enumerate(embeddings):
                if len(embedding) != self.dimensions:
                    raise ValueError(
                        f"Embedding {i}: Expected {self.dimensions} dimensions, "
                        f"got {len(embedding)}"
                    )
            
            return embeddings

    def count_tokens(self, text: str) -> int:
        """Estimate token count for text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        # Rough approximation: ~4 characters per token for English
        # This is a simple heuristic; actual tokenization depends on the model
        return len(text) // 4

    async def count_tokens_batch(self, texts: List[str]) -> int:
        """Estimate total token count for multiple texts.
        
        Args:
            texts: List of texts to count tokens for
            
        Returns:
            Total estimated token count
        """
        return sum(self.count_tokens(text) for text in texts)
