"""Unit tests for EmbeddingCache."""

import json
from pathlib import Path
from unittest.mock import patch, mock_open

import pytest

from src.llm.embedding_cache import EmbeddingCache


class TestEmbeddingCache:
    """Tests for EmbeddingCache."""

    def test_cache_creation(self, tmp_path):
        """Test creating a new cache."""
        cache_dir = tmp_path / "cache"
        cache = EmbeddingCache(cache_dir=cache_dir)

        assert cache.cache_dir == cache_dir
        assert cache.cache_file == cache_dir / "embeddings.json"
        assert cache._cache == {}

    def test_cache_directory_created(self, tmp_path):
        """Test that cache directory is created."""
        cache_dir = tmp_path / "new_cache_dir"
        assert not cache_dir.exists()

        EmbeddingCache(cache_dir=cache_dir)

        assert cache_dir.exists()

    def test_get_and_set(self, tmp_path):
        """Test getting and setting embeddings."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        # Set an embedding
        cache.set("test text", [0.1, 0.2, 0.3])

        # Get the embedding
        result = cache.get("test text")

        assert result == [0.1, 0.2, 0.3]

    def test_get_missing_embedding(self, tmp_path):
        """Test getting an embedding that doesn't exist."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        result = cache.get("nonexistent text")

        assert result is None

    def test_get_batch(self, tmp_path):
        """Test getting embeddings in batch."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        cache.set("text1", [0.1])
        cache.set("text2", [0.2])

        results, missing = cache.get_batch(["text1", "text2", "text3"])

        assert len(results) == 3
        assert results[0] == [0.1]
        assert results[1] == [0.2]
        assert results[2] is None
        assert missing == [2]  # Index of missing embedding

    def test_set_batch(self, tmp_path):
        """Test setting embeddings in batch."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        cache.set_batch(["text1", "text2"], [[0.1], [0.2]])

        assert cache.get("text1") == [0.1]
        assert cache.get("text2") == [0.2]

    def test_cache_stats_empty(self, tmp_path):
        """Test stats on empty cache."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        stats = cache.get_stats()

        assert stats["total_cached"] == 0
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate"] == "0.0%"

    def test_cache_stats_with_data(self, tmp_path):
        """Test stats with cached data."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        cache.set("text1", [0.1])
        cache.get("text1")  # Hit
        cache.get("text2")  # Miss

        stats = cache.get_stats()

        assert stats["total_cached"] == 1
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == "50.0%"

    def test_cache_save_and_load(self, tmp_path):
        """Test saving and loading cache from disk."""
        cache_dir = tmp_path / "cache"

        # Create cache and add data
        cache1 = EmbeddingCache(cache_dir=cache_dir)
        cache1.set("text1", [0.1, 0.2])
        cache1.save()

        # Create new cache instance (should load from disk)
        cache2 = EmbeddingCache(cache_dir=cache_dir)

        assert cache2.get("text1") == [0.1, 0.2]

    def test_cache_clear(self, tmp_path):
        """Test clearing the cache."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")
        cache.set("text1", [0.1])
        cache.save()

        cache.clear()

        assert cache._cache == {}
        assert not cache.cache_file.exists()

    def test_context_manager(self, tmp_path):
        """Test using cache as context manager."""
        cache_dir = tmp_path / "cache"

        with EmbeddingCache(cache_dir=cache_dir) as cache:
            cache.set("text1", [0.1])

        # Verify saved on exit
        cache2 = EmbeddingCache(cache_dir=cache_dir)
        assert cache2.get("text1") == [0.1]

    def test_load_corrupted_cache(self, tmp_path, capsys):
        """Test loading corrupted cache file."""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cache_file = cache_dir / "embeddings.json"

        # Write invalid JSON
        cache_file.write_text("invalid json")

        cache = EmbeddingCache(cache_dir=cache_dir)

        # Should handle gracefully
        assert cache._cache == {}

    def test_save_error_handling(self, tmp_path, capsys):
        """Test error handling during save."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")
        cache.set("text1", [0.1])

        # Make directory read-only to cause error
        with patch.object(Path, "open", side_effect=IOError("Write error")):
            cache.save()  # Should not raise


class TestEmbeddingCacheKeyGeneration:
    """Tests for cache key generation."""

    def test_key_generation_consistency(self, tmp_path):
        """Test that same text generates same key."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        key1 = cache._get_key("test text")
        key2 = cache._get_key("test text")

        assert key1 == key2
        assert len(key1) == 64  # SHA256 hex length

    def test_key_generation_uniqueness(self, tmp_path):
        """Test that different texts generate different keys."""
        cache = EmbeddingCache(cache_dir=tmp_path / "cache")

        key1 = cache._get_key("text1")
        key2 = cache._get_key("text2")

        assert key1 != key2
