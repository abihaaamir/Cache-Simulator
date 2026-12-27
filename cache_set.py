"""Cache set representation managing blocks and replacement policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from simulator.cache_block import CacheBlock
from simulator.replacement import ReplacementPolicy


@dataclass(frozen=True)
class SetAccessResult:
    """Outcome of accessing a single CacheSet."""

    hit: bool
    way_index: int
    evicted_block_number: Optional[int] = None


class CacheSet:
    """A single set inside a cache containing ``associativity`` blocks (ways)."""

    def __init__(
        self,
        associativity: int,
        policy: Optional[ReplacementPolicy] = None,
    ) -> None:
        if associativity < 1:
            raise ValueError(f"Associativity must be >= 1, got {associativity}.")
        if associativity > 1 and policy is None:
            raise ValueError(
                "A replacement policy is required when associativity > 1."
            )
        self.associativity = associativity
        self.policy = policy
        self.blocks: List[CacheBlock] = [CacheBlock() for _ in range(associativity)]
        self._access_tick = 0

    def access(
        self,
        tag: int,
        block_number: int,
        is_write: bool = False,
    ) -> SetAccessResult:
        """Look up ``tag`` in this set; insert or evict on a miss.

        Args:
            tag: Computed tag bits for the memory address.
            block_number: Full memory block number (address // block_size).
            is_write: True if the memory operation is a write ('W').

        Returns:
            SetAccessResult indicating hit/miss, target way index, and any
            evicted memory block number.
        """
        self._access_tick += 1

        # 1. Check for a cache hit among valid blocks
        for way_idx, block in enumerate(self.blocks):
            if block.valid and block.tag == tag:
                block.last_accessed = self._access_tick
                if is_write:
                    block.dirty = True
                if self.policy is not None:
                    self.policy.on_access(way_idx)
                return SetAccessResult(hit=True, way_index=way_idx)

        # 2. Cache miss: look for an empty (invalid) block first
        for way_idx, block in enumerate(self.blocks):
            if not block.valid:
                block.valid = True
                block.tag = tag
                block.block_number = block_number
                block.dirty = is_write
                block.last_accessed = self._access_tick
                block.inserted_at = self._access_tick
                if self.policy is not None:
                    self.policy.on_insert(way_idx)
                return SetAccessResult(hit=False, way_index=way_idx)

        # 3. Set is full: select a victim block to replace
        if self.associativity == 1:
            victim_idx = 0
        else:
            assert self.policy is not None
            victim_idx = self.policy.select_victim(self.blocks)

        victim = self.blocks[victim_idx]
        evicted_block_number = victim.block_number

        victim.valid = True
        victim.tag = tag
        victim.block_number = block_number
        victim.dirty = is_write
        victim.last_accessed = self._access_tick
        victim.inserted_at = self._access_tick

        if self.policy is not None:
            self.policy.on_insert(victim_idx)

        return SetAccessResult(
            hit=False,
            way_index=victim_idx,
            evicted_block_number=evicted_block_number,
        )

    def reset(self) -> None:
        """Reset all blocks and replacement policy metadata in this set."""
        for block in self.blocks:
            block.reset()
        if self.policy is not None:
            self.policy.reset()
        self._access_tick = 0
