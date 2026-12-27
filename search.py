"""Linear Search vs Binary Search memory workload generators."""

from __future__ import annotations

from typing import Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def _build_sorted_array_and_queries(size: int, num_queries: int) -> tuple[np.ndarray, list[int]]:
    arr = np.arange(0, size * 2, 2, dtype=np.int64)
    rng = np.random.default_rng(42)
    # Half guaranteed hits, half likely misses (odd numbers)
    present_keys = rng.choice(arr, size=num_queries // 2, replace=True)
    absent_keys = rng.integers(0, size * 2, size=num_queries - (num_queries // 2)) * 2 + 1
    queries = [int(k) for k in np.concatenate([present_keys, absent_keys])]
    return arr, queries


def run_linear_search(
    size: int = 2000,
    num_queries: int = 100,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute linear search queries on a sorted array and record element reads."""
    if size <= 0 or num_queries <= 0:
        raise ValueError("size and num_queries must be positive.")

    arr, queries = _build_sorted_array_and_queries(size, num_queries)
    elem_size = arr.itemsize
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_addr = gen.allocate_region("Search_Array", size, elem_size)

    for target in queries:
        for idx in range(size):
            gen.record_read(gen.element_address(base_addr, idx, elem_size))
            val = int(arr[idx])
            if val == target or val > target:
                break

    return gen.build_trace(
        workload_name="Linear Search",
        input_size=f"{size} elements ({num_queries} queries)",
    )


def run_binary_search(
    size: int = 2000,
    num_queries: int = 100,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute binary search queries on a sorted array and record element reads."""
    if size <= 0 or num_queries <= 0:
        raise ValueError("size and num_queries must be positive.")

    arr, queries = _build_sorted_array_and_queries(size, num_queries)
    elem_size = arr.itemsize
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_addr = gen.allocate_region("Search_Array", size, elem_size)

    for target in queries:
        low = 0
        high = size - 1
        while low <= high:
            mid = (low + high) // 2
            gen.record_read(gen.element_address(base_addr, mid, elem_size))
            val = int(arr[mid])
            if val == target:
                break
            if val < target:
                low = mid + 1
            else:
                high = mid - 1

    return gen.build_trace(
        workload_name="Binary Search",
        input_size=f"{size} elements ({num_queries} queries)",
    )
