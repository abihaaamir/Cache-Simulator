"""Replacement policy implementations for associative cache sets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict, deque
import random
from typing import Deque, Optional, Sequence

from simulator.cache_block import CacheBlock


class ReplacementPolicy(ABC):
    """Abstract base class for cache replacement policies."""

    name: str = "Base"

    @abstractmethod
    def on_access(self, way_index: int) -> None:
        """Update policy metadata on a cache hit to ``way_index``."""

    @abstractmethod
    def on_insert(self, way_index: int) -> None:
        """Update policy metadata when ``way_index`` receives a new block."""

    @abstractmethod
    def select_victim(self, blocks: Sequence[CacheBlock]) -> int:
        """Select and return the way index to evict from a full cache set."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal replacement tracking metadata."""


class LRU(ReplacementPolicy):
    """Least Recently Used replacement policy.

    Maintains an OrderedDict mapping way indices to None, ordered from
    least-recently-used (front) to most-recently-used (back).
    """

    name: str = "LRU"

    def __init__(self) -> None:
        self._order: OrderedDict[int, None] = OrderedDict()

    def on_access(self, way_index: int) -> None:
        """Move ``way_index`` to the most-recently-used position."""
        if way_index in self._order:
            self._order.move_to_end(way_index)
        else:
            self._order[way_index] = None

    def on_insert(self, way_index: int) -> None:
        """Insert ``way_index`` as the most-recently-used block."""
        if way_index in self._order:
            self._order.move_to_end(way_index)
        else:
            self._order[way_index] = None

    def select_victim(self, blocks: Sequence[CacheBlock]) -> int:
        """Return the least-recently-used way index."""
        if self._order:
            victim_way, _ = self._order.popitem(last=False)
            return victim_way
        # Fallback if metadata was empty (e.g. direct manual block population)
        valid_indices = [i for i, b in enumerate(blocks) if b.valid]
        if not valid_indices:
            return 0
        return min(valid_indices, key=lambda idx: blocks[idx].last_accessed)

    def reset(self) -> None:
        """Reset LRU recency order."""
        self._order.clear()


class FIFO(ReplacementPolicy):
    """First-In, First-Out replacement policy.

    Evicts the block that was inserted earliest, regardless of subsequent hits.
    """

    name: str = "FIFO"

    def __init__(self) -> None:
        self._queue: Deque[int] = deque()

    def on_access(self, way_index: int) -> None:
        """Hits do not alter insertion order in FIFO."""
        return None

    def on_insert(self, way_index: int) -> None:
        """Append ``way_index`` to the back of the FIFO queue."""
        if way_index in self._queue:
            self._queue.remove(way_index)
        self._queue.append(way_index)

    def select_victim(self, blocks: Sequence[CacheBlock]) -> int:
        """Return the oldest inserted way index."""
        if self._queue:
            return self._queue.popleft()
        valid_indices = [i for i, b in enumerate(blocks) if b.valid]
        if not valid_indices:
            return 0
        return min(valid_indices, key=lambda idx: blocks[idx].inserted_at)

    def reset(self) -> None:
        """Clear the FIFO insertion queue."""
        self._queue.clear()


class RandomReplacement(ReplacementPolicy):
    """Random replacement policy.

    Evicts a uniformly random way from the cache set. Supports an optional RNG
    seed for reproducible experiments and deterministic unit testing.
    """

    name: str = "Random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._seed = seed
        self._rng = random.Random(seed)

    def on_access(self, way_index: int) -> None:
        """Random replacement does not track access history."""
        return None

    def on_insert(self, way_index: int) -> None:
        """Random replacement does not track insertion order."""
        return None

    def select_victim(self, blocks: Sequence[CacheBlock]) -> int:
        """Choose a random valid way index (or any way if none marked valid)."""
        valid_indices = [i for i, b in enumerate(blocks) if b.valid]
        candidates = valid_indices if valid_indices else list(range(len(blocks)))
        return self._rng.choice(candidates)

    def reset(self) -> None:
        """Reset RNG state to initial seed if seeded."""
        self._rng = random.Random(self._seed)


SUPPORTED_POLICIES = ("LRU", "FIFO", "Random")


def create_policy(policy_name: str, seed: Optional[int] = None) -> ReplacementPolicy:
    """Factory function to instantiate a replacement policy by name.

    Args:
        policy_name: Case-insensitive policy name ("LRU", "FIFO", or "Random").
        seed: Optional random seed (used only by RandomReplacement).

    Raises:
        ValueError: If ``policy_name`` is not recognized.
    """
    normalized = policy_name.strip().lower()
    if normalized == "lru":
        return LRU()
    if normalized == "fifo":
        return FIFO()
    if normalized in ("random", "randomreplacement", "random_replacement"):
        return RandomReplacement(seed=seed)
    raise ValueError(
        f"Unsupported replacement policy '{policy_name}'. "
        f"Choose from: {', '.join(SUPPORTED_POLICIES)}."
    )
