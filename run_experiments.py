"""Reproduce all experimental results (CSV, graphs, trace samples) for the report."""
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments.experiment_runner import ExperimentRunner as R
from simulator.cache import CacheConfig
from simulator.cache_simulator import CacheSimulator
from workloads.array import run_array_traversal
from workloads.linked_list import run_linked_list_traversal
from workloads.matrix import run_matrix_ijk, run_matrix_ikj
from workloads.search import run_binary_search, run_linear_search

JOBS = [(f, n) for f in (run_matrix_ijk, run_matrix_ikj) for n in (32, 64)] + [
    (f, n) for f in (run_array_traversal, run_linked_list_traversal,
                     run_linear_search, run_binary_search) for n in (5000, 10000)]
BASE = CacheConfig(4096, 32, "Set Associative", 4, "LRU")
SWEEPS = {"capacity": (R.build_capacity_sweep, "Cache Capacity"),
          "block_size": (R.build_block_size_sweep, "Block Size"),
          "associativity": (R.build_associativity_sweep, "Associativity"),
          "policy": (R.build_policy_sweep, "Replacement Policy")}


def work(job):
    func, size = job
    trace = func(size)
    name = f"{trace.workload_name} [{size}]"
    safe = "".join(c if c.isalnum() else "_" for c in name)
    lines = [f"{op} 0x{a:08X}" for op, a in trace.accesses[:500]]
    Path("results/trace_samples").mkdir(parents=True, exist_ok=True)
    Path(f"results/trace_samples/{safe}.txt").write_text(
        f"# {name}; input={trace.input_size}; total accesses={trace.total_accesses}\n"
        + "\n".join(lines) + "\n")
    rows = []
    for sweep, (build, _) in SWEEPS.items():
        for cfg in build(BASE):
            res = CacheSimulator(cfg).run(trace.accesses, trace.workload_name, trace.input_size)
            rows.append({"Experiment": sweep, **res.to_csv_row()})
    return rows


if __name__ == "__main__":
    csv_dir, graph_dir = Path("results/csv"), Path("results/graphs")
    csv_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        df = pd.DataFrame([row for rows in pool.map(work, JOBS) for row in rows])
    df.to_csv(csv_dir / "all_results.csv", index=False)
    for sweep, (_, column) in SWEEPS.items():
        part = df[df["Experiment"] == sweep]
        part.to_csv(csv_dir / f"{sweep}.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        # left: smaller input size, right: larger
        for pos, ax in enumerate(axes):
            for workload, group in part.groupby("Workload Name", sort=False):
                size = list(dict.fromkeys(group["Input Size"]))[pos]
                g = group[group["Input Size"] == size]
                ax.plot(g[column].astype(str), g["Hit Rate"] * 100, marker="o", label=workload)
            ax.set_title(["Smaller input", "Larger input"][pos])
            ax.set_xlabel(column)
            ax.tick_params(axis="x", labelsize=8, rotation=20)
            ax.set_ylim(-3, 103)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Hit rate (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(graph_dir / f"{sweep}.png", dpi=160)
        plt.close(fig)
    print(f"{len(df)} results written")
