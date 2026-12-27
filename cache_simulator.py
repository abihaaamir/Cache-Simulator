"""Cache simulation runner and statistics aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Tuple, Union

from simulator.cache import Cache, CacheConfig

TraceItem = Union[Tuple[str, int], int]


@dataclass(frozen=True)
class SimulationResult:
    """Complete result record for a single cache simulation run."""

    config: CacheConfig
    workload_name: str
    input_size: str
    total_accesses: int
    hits: int
    misses: int
    hit_rate: float
    miss_rate: float
    read_hits: int
    read_misses: int
    write_hits: int
    write_misses: int
    evictions: int

    def verify_invariant(self) -> None:
        """Verify Cache Hits + Cache Misses == Total Memory Accesses."""
        if self.hits + self.misses != self.total_accesses:
            raise AssertionError(
                f"Invariant violated: hits ({self.hits}) + misses ({self.misses}) "
                f"!= total_accesses ({self.total_accesses})."
            )

    def to_csv_row(self) -> dict[str, object]:
        """Convert simulation result into a dictionary matching the required CSV schema."""
        return {
            "Workload Name": self.workload_name,
            "Input Size": self.input_size,
            "Trace Length": self.total_accesses,
            "Cache Capacity": self.config.capacity_label,
            "Block Size": f"{self.config.block_size_bytes} B",
            "Cache Organization": self.config.organization,
            "Associativity": self.config.associativity_label,
            "Replacement Policy": self.config.policy_label,
            "Cache Hits": self.hits,
            "Cache Misses": self.misses,
            "Hit Rate": round(self.hit_rate, 6),
            "Miss Rate": round(self.miss_rate, 6),
        }


class CacheSimulator:
    """Executes memory-access traces against a configured Cache instance."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.cache = Cache(config)

    def run(
        self,
        accesses: Iterable[TraceItem],
        workload_name: str = "Custom Trace",
        input_size: str = "N/A",
        total_hint: Optional[int] = None,
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
    ) -> SimulationResult:
        """Simulate all memory accesses in ``accesses`` from a fresh cache state.

        Args:
            accesses: Sequence/iterable of ``(op, address)`` tuples or integer addresses.
            workload_name: Name of the workload that produced the trace.
            input_size: Input size descriptor for reporting.
            total_hint: Optional known trace length for progress reporting.
            progress_callback: Optional callback invoked periodically as
                ``progress_callback(processed_count, total_hint)``.

        Returns:
            SimulationResult containing hit/miss counts, rates, and breakdown.
        """
        self.cache.reset()

        total_accesses = 0
        hits = 0
        misses = 0
        read_hits = 0
        read_misses = 0
        write_hits = 0
        write_misses = 0
        evictions = 0

        report_interval = 10_000

        for item in accesses:
            if isinstance(item, tuple):
                op, address = item[0], int(item[1])
            elif hasattr(item, "op") and hasattr(item, "address"):
                op, address = item.op, int(item.address)
            else:
                op, address = "R", int(item)

            result = self.cache.access(address, op)
            total_accesses += 1

            is_write = op.upper() == "W"
            if result.hit:
                hits += 1
                if is_write:
                    write_hits += 1
                else:
                    read_hits += 1
            else:
                misses += 1
                if is_write:
                    write_misses += 1
                else:
                    read_misses += 1
                if result.evicted_block_number is not None:
                    evictions += 1

            if progress_callback is not None and total_accesses % report_interval == 0:
                progress_callback(total_accesses, total_hint)

        if progress_callback is not None:
            progress_callback(total_accesses, total_hint)

        if total_accesses > 0:
            hit_rate = hits / total_accesses
            miss_rate = misses / total_accesses
        else:
            hit_rate = 0.0
            miss_rate = 0.0

        sim_result = SimulationResult(
            config=self.config,
            workload_name=workload_name,
            input_size=input_size,
            total_accesses=total_accesses,
            hits=hits,
            misses=misses,
            hit_rate=hit_rate,
            miss_rate=miss_rate,
            read_hits=read_hits,
            read_misses=read_misses,
            write_hits=write_hits,
            write_misses=write_misses,
            evictions=evictions,
        )
        sim_result.verify_invariant()
        return sim_result
