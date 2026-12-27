"""Unit tests for LRU, FIFO, and Random replacement policies."""

from simulator.cache import CacheConfig
from simulator.cache_block import CacheBlock
from simulator.cache_simulator import CacheSimulator
from simulator.replacement import FIFO, LRU, RandomReplacement, create_policy


def test_lru_evicts_least_recently_used() -> None:
    # 1024 B, 16 B block, 2-way -> 32 sets. Blocks 0, 32, 64 -> set 0.
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Set Associative",
        associativity=2,
        replacement_policy="LRU",
    )
    sim = CacheSimulator(config)
    b0, b32, b64 = 0 * 16, 32 * 16, 64 * 16
    # Access b0, b32, then touch b0 (so b32 becomes LRU), then access b64 -> b32 evicted
    res = sim.run([("R", b0), ("R", b32), ("R", b0), ("R", b64), ("R", b0)])
    assert res.hits == 2  # second b0 and third b0
    assert res.misses == 3


def test_fifo_ignores_hits_and_evicts_oldest_inserted() -> None:
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Set Associative",
        associativity=2,
        replacement_policy="FIFO",
    )
    sim = CacheSimulator(config)
    b0, b32, b64 = 0 * 16, 32 * 16, 64 * 16
    # Insert b0, b32. Hit b0 (FIFO does NOT refresh b0!).
    # Insert b64 -> evicts b0 (oldest inserted), keeping b32.
    # Subsequent access to b32 is a HIT, whereas b0 is a MISS.
    res = sim.run(
        [
            ("R", b0),   # miss
            ("R", b32),  # miss
            ("R", b0),   # hit
            ("R", b64),  # miss, evicts b0
            ("R", b32),  # hit
            ("R", b0),   # miss
        ]
    )
    assert res.hits == 2
    assert res.misses == 4


def test_random_replacement_selects_valid_way_and_is_reproducible_with_seed() -> None:
    blocks = [CacheBlock(valid=True, tag=i, block_number=i) for i in range(4)]
    policy_a = RandomReplacement(seed=123)
    policy_b = RandomReplacement(seed=123)

    victims_a = [policy_a.select_victim(blocks) for _ in range(10)]
    victims_b = [policy_b.select_victim(blocks) for _ in range(10)]
    assert victims_a == victims_b
    assert all(0 <= v < 4 for v in victims_a)


def test_policy_factory_and_reset() -> None:
    lru = create_policy("lru")
    fifo = create_policy("FIFO")
    rand = create_policy("Random", seed=7)

    assert isinstance(lru, LRU)
    assert isinstance(fifo, FIFO)
    assert isinstance(rand, RandomReplacement)

    lru.on_insert(0)
    lru.on_insert(1)
    lru.on_access(0)
    assert lru.select_victim([CacheBlock(valid=True), CacheBlock(valid=True)]) == 1
    lru.reset()

    fifo.on_insert(0)
    fifo.on_insert(1)
    assert fifo.select_victim([CacheBlock(valid=True), CacheBlock(valid=True)]) == 0
    fifo.reset()
