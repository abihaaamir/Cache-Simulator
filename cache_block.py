"""Representation of a single cache line/block."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class CacheBlock:
    """Represents a single block (cache line) inside a CacheSet.

    Attributes:
        valid: Whether the block currently holds valid data.
        tag: Tag bits of the stored memory block, or None if invalid.
        block_number: Full memory block number (address // block_size), or None.
        dirty: Whether the block has been written to while in cache.
        last_accessed: Logical access counter when the block was last touched.
        inserted_at: Logical access counter when the block was inserted.
    """

    valid: bool = False
    tag: Optional[int] = None
    block_number: Optional[int] = None
    dirty: bool = False
    last_accessed: int = 0
    inserted_at: int = 0

    def reset(self) -> None:
        """Clear the cache block to an empty, invalid state."""
        self.valid = False
        self.tag = None
        self.block_number = None
        self.dirty = False
        self.last_accessed = 0
        self.inserted_at = 0
