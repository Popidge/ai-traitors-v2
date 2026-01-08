"""Test EmbeddingClient functionality."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.llm.embedding_client import EmbeddingClient


@pytest.mark.asyncio
async def test_embed_single_text():
    """Test embedding generation for a single text."""
    client = EmbeddingClient(
        api_key="test_key",
        model="qwen/qwen3-embedding-8b",
        dimensions=512
    )
    
    text = "Test text for embedding"
    
    # Mock the OpenRouter API response
    mock_response = {
        "data": [{
            "embedding": [0.1] * 512
        }]
    }
    
    # Create mock response object
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = mock_response
    mock_http_response.raise_for_status.return_value = None
    
    with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_http_response
        
        # Call embed method
        embedding = await client.embed(text)
        
        # Verify embedding
        assert len(embedding) == 512
        assert all(isinstance(x, float) for x in embedding)
        
        # Verify API was called correctly
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_embed_batch():
    """Test embedding generation for multiple texts."""
    client = EmbeddingClient(
        api_key="test_key",
        model="qwen/qwen3-embedding-8b",
        dimensions=512
    )
    
    texts = ["Text 1", "Text 2", "Text 3"]
    
    # Mock the OpenRouter API response
    mock_response = {
        "data": [
            {"embedding": [0.1] * 512},
            {"embedding": [0.2] * 512},
            {"embedding": [0.3] * 512}
        ]
    }
    
    # Create mock response object
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = mock_response
    mock_http_response.raise_for_status.return_value = None
    
    with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_http_response
        
        # Call embed_batch method
        embeddings = await client.embed_batch(texts)
        
        # Verify embeddings
        assert len(embeddings) == 3
        assert all(len(emb) == 512 for emb in embeddings)
        
        # Verify API was called once with batch
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_embed_empty_text():
    """Test that empty text raises ValueError."""
    client = EmbeddingClient(api_key="test_key")
    
    with pytest.raises(ValueError, match="Text cannot be empty"):
        await client.embed("")


@pytest.mark.asyncio
async def test_embed_empty_batch():
    """Test that empty batch raises ValueError."""
    client = EmbeddingClient(api_key="test_key")
    
    with pytest.raises(ValueError, match="Texts list cannot be empty"):
        await client.embed_batch([])


@pytest.mark.asyncio
async def test_embed_batch_with_empty_texts():
    """Test that batch with only empty strings raises ValueError."""
    client = EmbeddingClient(api_key="test_key")
    
    with pytest.raises(ValueError, match="All texts are empty"):
        await client.embed_batch(["", "  ", "\t"])


def test_count_tokens():
    """Test token counting."""
    client = EmbeddingClient(api_key="test_key")
    
    # Test various texts
    assert client.count_tokens("Hello") == 1  # 5 chars // 4
    assert client.count_tokens("Hello world") == 2  # 11 chars // 4
    assert client.count_tokens("") == 0
    assert client.count_tokens("This is a longer text.") == 5  # 23 chars // 4


@pytest.mark.asyncio
async def test_invalid_embedding_dimensions():
    """Test that wrong embedding dimensions raises ValueError."""
    client = EmbeddingClient(
        api_key="test_key",
        dimensions=512
    )
    
    text = "Test text"
    
    # Mock response with wrong dimensions
    mock_response = {
        "data": [{
            "embedding": [0.1] * 256  # Wrong: 256 instead of 512
        }]
    }
    
    # Create mock response object
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = mock_response
    mock_http_response.raise_for_status.return_value = None
    
    with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_http_response
        
        with pytest.raises(ValueError, match="Expected 512 dimensions"):
            await client.embed(text)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
