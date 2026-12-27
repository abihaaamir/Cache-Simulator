"""Configurable CPU cache model with byte-addressed decomposition."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from simulator.cache_set import CacheSet, SetAccessResult
from simulator.replacement import SUPPORTED_POLICIES, create_policy

VALID_CAPACITIES_BYTES = (1024, 2048, 4096, 8192, 16384)
VALID_BLOCK_SIZES_BYTES = (16, 32, 64)
VALID_ORGANIZATIONS = ("Direct Mapped", "Fully Associative", "Set Associative")
VALID_ASSOCIATIVITIES = (2, 4, 8)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def normalize_organization(organization: str) -> str:
    """Normalize user-supplied cache organization string to canonical form."""
    key = organization.strip().lower().replace("_", " ").replace("-", " ")
    mapping = {
        "direct mapped": "Direct Mapped",
        "direct": "Direct Mapped",
        "dm": "Direct Mapped",
        "fully associative": "Fully Associative",
        "fully": "Fully Associative",
        "fa": "Fully Associative",
        "set associative": "Set Associative",
        "set": "Set Associative",
        "sa": "Set Associative",
    }
    if key not in mapping:
        raise ValueError(
            f"Invalid cache organization '{organization}'. "
            f"Must be one of: {', '.join(VALID_ORGANIZATIONS)}."
        )
    return mapping[key]


@dataclass(frozen=True)
class CacheConfig:
    """Validated cache configuration parameters.

    Attributes:
        capacity_bytes: Total cache data capacity in bytes (1 KB - 16 KB).
        block_size_bytes: Size of a single cache line/block in bytes (16, 32, 64).
        organization: One of "Direct Mapped", "Fully Associative", "Set Associative".
        associativity: Number of ways per set (1 for DM, total blocks for FA, 2/4/8 for SA).
        replacement_policy: "LRU", "FIFO", "Random", or None for Direct Mapped.
        random_seed: Optional seed for reproducible Random replacement.
    """

    capacity_bytes: int
    block_size_bytes: int
    organization: str
    associativity: int = 1
    replacement_policy: Optional[str] = "LRU"
    random_seed: Optional[int] = 42

    def __post_init__(self) -> None:
        if self.capacity_bytes not in VALID_CAPACITIES_BYTES:
            valid_kb = ", ".join(f"{c // 1024} KB" for c in VALID_CAPACITIES_BYTES)
            raise ValueError(
                f"Invalid cache capacity {self.capacity_bytes} bytes. "
                f"Supported capacities: {valid_kb}."
            )

        if self.block_size_bytes not in VALID_BLOCK_SIZES_BYTES:
            valid_bs = ", ".join(f"{b} B" for b in VALID_BLOCK_SIZES_BYTES)
            raise ValueError(
                f"Invalid block size {self.block_size_bytes} bytes. "
                f"Supported block sizes: {valid_bs}."
            )

        canonical_org = normalize_organization(self.organization)
        object.__setattr__(self, "organization", canonical_org)

        total_blocks = self.capacity_bytes // self.block_size_bytes
        if total_blocks < 1 or self.capacity_bytes % self.block_size_bytes != 0:
            raise ValueError(
                "Cache capacity must be an exact multiple of block size."
            )

        if canonical_org == "Direct Mapped":
            object.__setattr__(self, "associativity", 1)
            object.__setattr__(self, "replacement_policy", None)
        elif canonical_org == "Fully Associative":
            object.__setattr__(self, "associativity", total_blocks)
            self._validate_policy()
        else:  # Set Associative
            if self.associativity not in VALID_ASSOCIATIVITIES:
                raise ValueError(
                    f"Invalid set-associative associativity {self.associativity}. "
                    f"Supported values: 2, 4, 8."
                )
            if self.capacity_bytes % (self.block_size_bytes * self.associativity) != 0:
                raise ValueError(
                    "Capacity must be divisible by (Block Size × Associativity)."
                )
            num_sets = self.capacity_bytes // (
                self.block_size_bytes * self.associativity
            )
            if num_sets < 1 or not _is_power_of_two(num_sets):
                raise ValueError(
                    f"Calculated number of sets ({num_sets}) must be a power of 2 >= 1."
                )
            self._validate_policy()

    def _validate_policy(self) -> None:
        if self.replacement_policy is None:
            raise ValueError(
                f"{self.organization} caches require a replacement policy "
                f"({', '.join(SUPPORTED_POLICIES)})."
            )
        normalized = self.replacement_policy.strip().lower()
        canonical_map = {"lru": "LRU", "fifo": "FIFO", "random": "Random"}
        if normalized not in canonical_map:
            raise ValueError(
                f"Invalid replacement policy '{self.replacement_policy}'. "
                f"Supported policies: {', '.join(SUPPORTED_POLICIES)}."
            )
        object.__setattr__(self, "replacement_policy", canonical_map[normalized])

    @property
    def num_blocks(self) -> int:
        """Total number of cache blocks."""
        return self.capacity_bytes // self.block_size_bytes

    @property
    def num_sets(self) -> int:
        """Number of cache sets = Capacity / (Block Size × Associativity)."""
        return self.capacity_bytes // (self.block_size_bytes * self.associativity)

    @property
    def offset_bits(self) -> int:
        """Number of byte-offset bits within a block."""
        return int(math.log2(self.block_size_bytes))

    @property
    def index_bits(self) -> int:
        """Number of set-index bits."""
        return int(math.log2(self.num_sets)) if self.num_sets > 1 else 0

    @property
    def capacity_label(self) -> str:
        """Human-readable capacity label such as '4 KB'."""
        return f"{self.capacity_bytes // 1024} KB"

    @property
    def associativity_label(self) -> str:
        """Human-readable associativity label."""
        if self.organization == "Direct Mapped":
            return "1-way"
        if self.organization == "Fully Associative":
            return f"{self.associativity}-way (Full)"
        return f"{self.associativity}-way"

    @property
    def policy_label(self) -> str:
        """Human-readable replacement policy label."""
        return self.replacement_policy if self.replacement_policy else "None (Direct Mapped)"


class Cache:
    """CPU Cache model performing byte-addressed lookup, insertion, and eviction."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.num_sets = config.num_sets
        self.block_size = config.block_size_bytes
        self.associativity = config.associativity
        self.offset_bits = config.offset_bits
        self.index_bits = config.index_bits

        self.sets: List[CacheSet] = []
        for set_idx in range(self.num_sets):
            if config.associativity == 1:
                policy = None
            else:
                assert config.replacement_policy is not None
                seed = (
                    config.random_seed + set_idx
                    if config.random_seed is not None
                    else None
                )
                policy = create_policy(config.replacement_policy, seed=seed)
            self.sets.append(CacheSet(associativity=self.associativity, policy=policy))

    def decompose_address(self, address: int) -> Tuple[int, int, int]:
        """Decompose a byte address into (block_number, set_index, tag).

        Formulas (byte-addressed):
            block_number = address // block_size
            set_index    = block_number % num_sets
            tag          = block_number // num_sets
        """
        if address < 0:
            raise ValueError(f"Memory address must be non-negative, got {address}.")
        block_number = address // self.block_size
        set_index = block_number % self.num_sets
        tag = block_number // self.num_sets
        return block_number, set_index, tag

    def access(self, address: int, access_type: str = "R") -> SetAccessResult:
        """Access the cache at a byte address.

        Args:
            address: Non-negative simulated byte address.
            access_type: 'R' for read or 'W' for write.

        Returns:
            SetAccessResult describing hit/miss, way index, and any eviction.
        """
        op = access_type.strip().upper()
        if op not in ("R", "W"):
            raise ValueError(
                f"Invalid access type '{access_type}'. Expected 'R' or 'W'."
            )
        block_number, set_index, tag = self.decompose_address(address)
        return self.sets[set_index].access(
            tag=tag,
            block_number=block_number,
            is_write=(op == "W"),
        )

    def reset(self) -> None:
        """Clear all sets in the cache."""
        for cache_set in self.sets:
            cache_set.reset()
