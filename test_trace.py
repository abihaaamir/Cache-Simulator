"""Unit tests for workload execution and memory trace generation."""

from pathlib import Path

from trace_generator.generator import TraceGenerator
from workloads.array import run_array_traversal
from workloads.linked_list import run_linked_list_traversal
from workloads.matrix import run_matrix_ijk, run_matrix_ikj
from workloads.search import run_binary_search, run_linear_search


def test_address_calculation_and_non_overlapping_regions() -> None:
    gen = TraceGenerator(base_start=0x10000000)
    base_a = gen.allocate_region("A", 100, 8)
    base_b = gen.allocate_region("B", 100, 8)
    assert base_a == 0x10000000
    assert base_b >= base_a + 100 * 8
    assert gen.element_address(base_a, 5, 8) == base_a + 40


def test_matrix_ijk_and_ikj_traces() -> None:
    trace_ijk = run_matrix_ijk(size=8)
    trace_ikj = run_matrix_ikj(size=8)

    # For N=8, inner loop executes 8^3 = 512 iterations with 3 accesses each = 1536
    assert trace_ijk.total_accesses == 2 * 8**3 + 8**2
    assert trace_ikj.total_accesses == 3 * 8**3 + 8**2
    assert trace_ijk.workload_name == "Matrix Multiplication (IJK)"
    assert trace_ikj.workload_name == "Matrix Multiplication (IKJ)"
    assert any(op == "W" for op, _ in trace_ijk.accesses)
    assert any(op == "R" for op, _ in trace_ijk.accesses)


def test_array_vs_linked_list_address_patterns() -> None:
    arr_trace = run_array_traversal(size=200, element_size=8)
    ll_trace = run_linked_list_traversal(size=200, node_size=32)

    assert arr_trace.total_accesses == 200
    assert ll_trace.total_accesses == 200

    # Array addresses are strictly contiguous (+8 bytes)
    arr_addrs = [addr for _, addr in arr_trace.accesses]
    diffs = {arr_addrs[i + 1] - arr_addrs[i] for i in range(len(arr_addrs) - 1)}
    assert diffs == {8}

    # Linked list addresses are non-contiguous across the heap arena
    ll_addrs = [addr for _, addr in ll_trace.accesses]
    ll_diffs = {ll_addrs[i + 1] - ll_addrs[i] for i in range(len(ll_addrs) - 1)}
    assert len(ll_diffs) > 1


def test_search_workloads() -> None:
    lin = run_linear_search(size=100, num_queries=10)
    bin_s = run_binary_search(size=100, num_queries=10)
    assert lin.total_accesses > bin_s.total_accesses
    assert bin_s.total_accesses > 0


def test_trace_save_and_load_roundtrip(tmp_path: Path) -> None:
    trace = run_array_traversal(size=50, element_size=8)
    saved_path = TraceGenerator.save_trace(trace, tmp_path)
    assert saved_path.exists()

    text = saved_path.read_text(encoding="utf-8")
    assert "0x" in text
    assert "# Workload: Sequential Array Traversal" in text

    loaded = TraceGenerator.load_trace(saved_path)
    assert loaded.workload_name == trace.workload_name
    assert loaded.input_size == trace.input_size
    assert loaded.total_accesses == trace.total_accesses
    assert loaded.accesses == trace.accesses
