"""Sequential array traversal workload."""

from __future__ import annotations

from typing import Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def run_array_traversal(
    size: int = 5000,
    element_size: int = 8,
    passes: int = 1,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute sequential traversal over a contiguous array and record reads.

    Args:
        size: Number of elements in the array.
        element_size: Element byte size (4 or 8 bytes).
        passes: Number of full sequential passes over the array.
        trace_gen: Optional TraceGenerator instance.
    """
    if size <= 0 or passes <= 0:
        raise ValueError("Array size and passes must be positive.")
    if element_size not in (4, 8):
        raise ValueError("element_size must be 4 or 8 bytes.")

    dtype = np.int32 if element_size == 4 else np.int64
    arr = np.arange(1, size + 1, dtype=dtype)

    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_addr = gen.allocate_region("Contiguous_Array", size, element_size)

    checksum = 0
    for _ in range(passes):
        for i in range(size):
            addr = gen.element_address(base_addr, i, element_size)
            gen.record_read(addr)
            checksum += int(arr[i])

    expected = passes * (size * (size + 1) // 2)
    if checksum != expected:
        raise RuntimeError("Array traversal checksum mismatch.")

    size_label = f"{size} elements" if passes == 1 else f"{size} elements ({passes} passes)"
    return gen.build_trace(
        workload_name="Sequential Array Traversal",
        input_size=size_label,
    )
