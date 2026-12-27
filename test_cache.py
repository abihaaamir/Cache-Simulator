"""Unit tests for cache configuration, address decomposition, and mapping modes."""

import pytest

from simulator.cache import Cache, CacheConfig
from simulator.cache_simulator import CacheSimulator


def test_direct_mapped_geometry_and_policy_ignored() -> None:
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Direct Mapped",
        associativity=4,  # Should be forced to 1 for direct mapped
        replacement_policy="LRU",  # Should be cleared to None
    )
    assert config.associativity == 1
    assert config.num_sets == 64
    assert config.num_blocks == 64
    assert config.replacement_policy is None
    assert config.offset_bits == 4
    assert config.index_bits == 6


def test_fully_associative_geometry() -> None:
    config = CacheConfig(
        capacity_bytes=2048,
        block_size_bytes=32,
        organization="Fully Associative",
        replacement_policy="FIFO",
    )
    assert config.num_sets == 1
    assert config.associativity == 64
    assert config.index_bits == 0
    assert config.offset_bits == 5


def test_set_associative_geometry() -> None:
    config = CacheConfig(
        capacity_bytes=4096,
        block_size_bytes=64,
        organization="Set Associative",
        associativity=4,
        replacement_policy="LRU",
    )
    # 4096 / (64 * 4) = 16 sets
    assert config.num_sets == 16
    assert config.num_blocks == 64
    assert config.offset_bits == 6
    assert config.index_bits == 4


def test_invalid_configurations_raise_value_error() -> None:
    # Unsupported capacity
    with pytest.raises(ValueError):
        CacheConfig(capacity_bytes=512, block_size_bytes=16, organization="Direct Mapped")

    # Unsupported block size
    with pytest.raises(ValueError):
        CacheConfig(capacity_bytes=1024, block_size_bytes=128, organization="Direct Mapped")

    # Unsupported organization
    with pytest.raises(ValueError):
        CacheConfig(capacity_bytes=1024, block_size_bytes=16, organization="2D Cache")

    # Unsupported set-associative way count
    with pytest.raises(ValueError):
        CacheConfig(
            capacity_bytes=1024,
            block_size_bytes=16,
            organization="Set Associative",
            associativity=3,
            replacement_policy="LRU",
        )

    # Missing replacement policy for associative caches
    with pytest.raises(ValueError):
        CacheConfig(
            capacity_bytes=1024,
            block_size_bytes=16,
            organization="Set Associative",
            associativity=2,
            replacement_policy=None,
        )

    # Unsupported replacement policy
    with pytest.raises(ValueError):
        CacheConfig(
            capacity_bytes=1024,
            block_size_bytes=16,
            organization="Fully Associative",
            replacement_policy="LFU",
        )


def test_address_decomposition_indexing_and_tag() -> None:
    # 1024 B / (16 B * 2-way) = 32 sets -> offset_bits=4, index_bits=5
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Set Associative",
        associativity=2,
        replacement_policy="LRU",
    )
    cache = Cache(config)

    # Address 0x00000234 = 564:
    # block_number = 564 // 16 = 35
    # set_index = 35 % 32 = 3
    # tag = 35 // 32 = 1
    block_num, set_idx, tag = cache.decompose_address(0x00000234)
    assert block_num == 35
    assert set_idx == 3
    assert tag == 1

    # Negative address must fail
    with pytest.raises(ValueError):
        cache.decompose_address(-4)


def test_direct_mapped_conflict_miss() -> None:
    # 1024 B, 16 B blocks -> 64 sets. Block 0 and Block 64 map to set 0.
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Direct Mapped",
    )
    sim = CacheSimulator(config)
    addr_b0 = 0x0000
    addr_b0_offset = 0x0008  # Same block 0 -> hit
    addr_b64 = 64 * 16       # 0x0400 -> same set 0, different tag -> evicts block 0
    trace = [
        ("R", addr_b0),
        ("R", addr_b0_offset),
        ("R", addr_b64),
        ("R", addr_b0),
    ]
    res = sim.run(trace)
    assert res.hits == 1
    assert res.misses == 3
    assert res.evictions == 2


def test_fully_associative_avoids_set_conflict() -> None:
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Fully Associative",
        replacement_policy="LRU",
    )
    sim = CacheSimulator(config)
    # Blocks 0, 64, 128 would all conflict in Direct Mapped, but fit easily in FA
    trace = [
        ("R", 0 * 16),
        ("R", 64 * 16),
        ("R", 128 * 16),
        ("R", 0 * 16),
        ("R", 64 * 16),
        ("R", 128 * 16),
    ]
    res = sim.run(trace)
    assert res.misses == 3
    assert res.hits == 3
    assert res.evictions == 0


def test_set_associative_two_way_behavior() -> None:
    # 1024 B, 16 B block, 2-way -> 32 sets. Blocks 0, 32, 64 all map to set 0.
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Set Associative",
        associativity=2,
        replacement_policy="LRU",
    )
    sim = CacheSimulator(config)
    b0 = 0 * 16
    b32 = 32 * 16
    b64 = 64 * 16

    trace = [
        ("R", b0),   # miss -> set 0: [b0]
        ("R", b32),  # miss -> set 0: [b0, b32]
        ("R", b0),   # hit  -> LRU order: [b32, b0]
        ("R", b64),  # miss -> evicts b32 -> [b0, b64]
        ("R", b0),   # hit
        ("R", b32),  # miss -> evicts b64
    ]
    res = sim.run(trace)
    assert res.hits == 2
    assert res.misses == 4
    assert res.evictions == 2
