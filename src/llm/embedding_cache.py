"""Content-addressed embedding cache for OpenRouter API.

This module provides caching for text embeddings to avoid redundant API calls.
Cache keys are SHA256 hashes of the text content, ensuring automatic
invalidation when text changes and deduplication of identical chunks.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional


class EmbeddingCache:
    """Content-addressed cache for text embeddings.

    Uses SHA256 hash of text as key. Stores cache as JSON for readability.
    Cache location: project_root/data/.embedding_cache/embeddings.json
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        """Initialize the embedding cache.

        Args:
            cache_dir: Directory for cache storage. Defaults to data/.embedding_cache
        """
        if cache_dir is None:
            # Default: project_root/data/.embedding_cache
            self.cache_dir = Path(__file__).parent.parent.parent / "data" / ".embedding_cache"
        else:
            self.cache_dir = Path(cache_dir)

        self.cache_file = self.cache_dir / "embeddings.json"
        self._cache: Dict[str, List[float]] = {}
        self._hits = 0
        self._misses = 0

        # Ensure cache directory exists
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load existing cache
        self._load()

    def _get_key(self, text: str) -> str:
        """Generate cache key from text using SHA256.

        Args:
            text: Text to hash

        Returns:
            SHA256 hex digest (64 characters)
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        """Load cache from disk if exists."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
                print(f"📦 Loaded {len(self._cache)} embeddings from cache")
            except (json.JSONDecodeError, IOError) as e:
                print(f"⚠️  Failed to load cache: {e}")
                self._cache = {}

    def _save(self) -> None:
        """Save cache to disk."""
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, indent=2)
        except IOError as e:
            print(f"⚠️  Failed to save cache: {e}")

    def get(self, text: str) -> Optional[List[float]]:
        """Get embedding from cache if exists.

        Args:
            text: Text to look up

        Returns:
            Embedding vector if cached, None otherwise
        """
        key = self._get_key(text)
        if key in self._cache:
            self._hits += 1
            return self._cache[key]
        self._misses += 1
        return None

    def set(self, text: str, embedding: List[float]) -> None:
        """Store embedding in cache.

        Args:
            text: Original text
            embedding: Embedding vector
        """
        key = self._get_key(text)
        self._cache[key] = embedding

    def get_batch(self, texts: List[str]) -> tuple[List[Optional[List[float]]], List[int]]:
        """Get embeddings for a batch of texts.

        Args:
            texts: List of texts to look up

        Returns:
            Tuple of (list of embeddings/None, list of indices that need API calls)
        """
        results: List[Optional[List[float]]] = []
        missing_indices: List[int] = []

        for i, text in enumerate(texts):
            embedding = self.get(text)
            results.append(embedding)
            if embedding is None:
                missing_indices.append(i)

        return results, missing_indices

    def set_batch(self, texts: List[str], embeddings: List[List[float]]) -> None:
        """Store multiple embeddings in cache.

        Args:
            texts: Original texts
            embeddings: Embedding vectors
        """
        for text, embedding in zip(texts, embeddings):
            self.set(text, embedding)

    def save(self) -> None:
        """Explicitly save cache to disk."""
        self._save()
        print(f"💾 Saved {len(self._cache)} embeddings to cache")

    def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dict with cache stats
        """
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0
        return {
            "total_cached": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.1f}%",
        }

    def clear(self) -> None:
        """Clear all cached embeddings."""
        self._cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
        print("🗑️  Cache cleared")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - auto-save."""
        self.save()
        return False
