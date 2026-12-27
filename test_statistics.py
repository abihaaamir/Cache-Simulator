"""Unit tests for simulation statistics invariants and CSV export."""

from pathlib import Path
import pandas as pd

from simulator.cache import CacheConfig
from simulator.cache_simulator import CacheSimulator
from workloads.matrix import run_matrix_ijk, run_matrix_ikj


def test_simulation_statistics_invariants() -> None:
    trace = run_matrix_ijk(size=8)
    config = CacheConfig(
        capacity_bytes=2048,
        block_size_bytes=32,
        organization="Set Associative",
        associativity=4,
        replacement_policy="LRU",
    )
    sim = CacheSimulator(config)
    result = sim.run(
        trace.accesses,
        workload_name=trace.workload_name,
        input_size=trace.input_size,
    )

    assert result.total_accesses == trace.total_accesses
    assert result.hits + result.misses == result.total_accesses
    assert abs(result.hit_rate - (result.hits / result.total_accesses)) < 1e-9
    assert abs(result.miss_rate - (result.misses / result.total_accesses)) < 1e-9
    assert abs((result.hit_rate + result.miss_rate) - 1.0) < 1e-9


def test_ikj_outperforms_ijk_on_same_cache() -> None:
    # 16x16 matrix = 256 elements * 8 bytes = 2048 B per matrix (6144 B total).
    # In a 2 KB cache, IKJ exhibits noticeably higher hit rate than IJK.
    trace_ijk = run_matrix_ijk(size=16)
    trace_ikj = run_matrix_ikj(size=16)
    config = CacheConfig(
        capacity_bytes=2048,
        block_size_bytes=64,
        organization="Set Associative",
        associativity=2,
        replacement_policy="LRU",
    )
    sim = CacheSimulator(config)
    res_ijk = sim.run(trace_ijk.accesses, trace_ijk.workload_name, trace_ijk.input_size)
    res_ikj = sim.run(trace_ikj.accesses, trace_ikj.workload_name, trace_ikj.input_size)
    assert res_ikj.hit_rate > res_ijk.hit_rate


def test_empty_trace_edge_case() -> None:
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=16,
        organization="Direct Mapped",
    )
    sim = CacheSimulator(config)
    res = sim.run([])
    assert res.total_accesses == 0
    assert res.hits == 0
    assert res.misses == 0
    assert res.hit_rate == 0.0
    assert res.miss_rate == 0.0


def test_csv_row_export_schema(tmp_path: Path) -> None:
    trace = run_matrix_ikj(size=8)
    config = CacheConfig(
        capacity_bytes=1024,
        block_size_bytes=32,
        organization="Direct Mapped",
    )
    result = CacheSimulator(config).run(
        trace.accesses,
        workload_name=trace.workload_name,
        input_size=trace.input_size,
    )
    df = pd.DataFrame([result.to_csv_row()])
    csv_path = tmp_path / "results.csv"
    df.to_csv(csv_path, index=False)

    reloaded = pd.read_csv(csv_path)
    expected_columns = [
        "Workload Name",
        "Input Size",
        "Trace Length",
        "Cache Capacity",
        "Block Size",
        "Cache Organization",
        "Associativity",
        "Replacement Policy",
        "Cache Hits",
        "Cache Misses",
        "Hit Rate",
        "Miss Rate",
    ]
    assert list(reloaded.columns) == expected_columns
    assert int(reloaded.loc[0, "Cache Hits"]) + int(reloaded.loc[0, "Cache Misses"]) == int(
        reloaded.loc[0, "Trace Length"]
    )


def test_batch_experiments_history_and_all_graphs(tmp_path: Path) -> None:
    from experiments.experiment_runner import ExperimentRunner

    runner = ExperimentRunner(results_dir=tmp_path)
    trace = run_matrix_ijk(size=8)
    base_cfg = CacheConfig(
        capacity_bytes=2048,
        block_size_bytes=32,
        organization="Set Associative",
        associativity=2,
        replacement_policy="LRU",
    )

    configs = (
        runner.build_capacity_sweep(base_cfg)
        + runner.build_block_size_sweep(base_cfg)
        + runner.build_associativity_sweep(base_cfg)
        + runner.build_policy_sweep(base_cfg)
    )
    results = runner.run_configurations(trace=trace, configs=configs, save_to_history=True)
    assert len(results) == len(configs)

    history = runner.load_history()
    assert len(history) == len(configs)

    csv_path = runner.export_csv(history, filename="batch_test.csv")
    assert csv_path.exists()

    graph_paths = runner.generate_all_graphs(history)
    assert len(graph_paths) == 7
    for gpath in graph_paths:
        assert gpath.exists()
        assert gpath.stat().st_size > 0

