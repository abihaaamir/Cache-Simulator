"""Matrix multiplication workloads (IJK and IKJ loop orders) using NumPy."""

from __future__ import annotations

from typing import Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def _execute_matrix_multiply(
    size: int,
    order: str,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Multiply two size×size row-major NumPy matrices and record memory accesses.

    Records reads from matrices A and B, and writes to matrix C.
    """
    if size <= 0:
        raise ValueError(f"Matrix dimension must be positive, got {size}.")

    rng = np.random.default_rng(42)
    mat_a = rng.uniform(0.0, 10.0, size=(size, size)).astype(np.float64)
    mat_b = rng.uniform(0.0, 10.0, size=(size, size)).astype(np.float64)
    mat_c = np.zeros((size, size), dtype=np.float64)

    elem_size = mat_a.itemsize  # 8 bytes for float64
    num_elements = size * size

    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_a = gen.allocate_region("Matrix_A", num_elements, elem_size)
    base_b = gen.allocate_region("Matrix_B", num_elements, elem_size)
    base_c = gen.allocate_region("Matrix_C", num_elements, elem_size)

    addr_fn = gen.element_address

    if order == "IJK":
        for i in range(size):
            row_offset = i * size
            for j in range(size):
                acc = 0.0
                c_idx = row_offset + j
                c_addr = addr_fn(base_c, c_idx, elem_size)
                for k in range(size):
                    a_addr = addr_fn(base_a, row_offset + k, elem_size)
                    b_addr = addr_fn(base_b, k * size + j, elem_size)
                    gen.record_read(a_addr)
                    gen.record_read(b_addr)
                    acc += float(mat_a[i, k] * mat_b[k, j])
                mat_c[i, j] = acc
                gen.record_write(c_addr)
    elif order == "IKJ":
        for i in range(size):
            row_offset = i * size
            for k in range(size):
                a_val = float(mat_a[i, k])
                a_addr = addr_fn(base_a, row_offset + k, elem_size)
                k_row_offset = k * size
                gen.record_read(a_addr)  # A[i][k] is loaded once, then kept in a register
                for j in range(size):
                    b_addr = addr_fn(base_b, k_row_offset + j, elem_size)
                    c_addr = addr_fn(base_c, row_offset + j, elem_size)
                    gen.record_read(b_addr)
                    gen.record_read(c_addr)
                    mat_c[i, j] += a_val * float(mat_b[k, j])
                    gen.record_write(c_addr)
    else:
        raise ValueError(f"Unsupported matrix loop order: {order}")

    # Verify actual computation accuracy against NumPy BLAS matmul
    if not np.allclose(mat_c, mat_a @ mat_b):
        raise RuntimeError("Matrix multiplication result verification failed.")

    return gen.build_trace(
        workload_name=f"Matrix Multiplication ({order})",
        input_size=f"{size}x{size}",
    )


def run_matrix_ijk(
    size: int = 32,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute IJK matrix multiplication and return its memory trace."""
    return _execute_matrix_multiply(size=size, order="IJK", trace_gen=trace_gen)


def run_matrix_ikj(
    size: int = 32,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute IKJ matrix multiplication and return its memory trace."""
    return _execute_matrix_multiply(size=size, order="IKJ", trace_gen=trace_gen)
