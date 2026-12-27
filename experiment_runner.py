"""Batch experiment execution, CSV persistence, history, and Matplotlib graphing."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import platform
import subprocess
from typing import Callable, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from simulator.cache import (
    VALID_ASSOCIATIVITIES,
    VALID_BLOCK_SIZES_BYTES,
    VALID_CAPACITIES_BYTES,
    CacheConfig,
)
from simulator.cache_simulator import CacheSimulator, SimulationResult
from simulator.replacement import SUPPORTED_POLICIES
from trace_generator.generator import MemoryTrace

CSV_COLUMNS = [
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


def _short_config_label(row: pd.Series) -> str:
    """Build a concise label for charts from a result row."""
    org = str(row["Cache Organization"])
    if org == "Direct Mapped":
        org_short = "DM"
    elif org == "Fully Associative":
        org_short = "FA"
    else:
        org_short = f"SA({row['Associativity']})"
    policy = str(row["Replacement Policy"])
    pol_short = "" if policy.startswith("None") else f"-{policy}"
    return f"{row['Cache Capacity']}/{row['Block Size']}/{org_short}{pol_short}"


class ExperimentRunner:
    """Runs batch cache experiments, manages CSV history, and generates graphs."""

    def __init__(self, results_dir: Path | str = "results") -> None:
        self.results_dir = Path(results_dir)
        self.traces_dir = self.results_dir / "traces"
        self.csv_dir = self.results_dir / "csv"
        self.graphs_dir = self.results_dir / "graphs"
        for directory in (self.traces_dir, self.csv_dir, self.graphs_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.history_path = self.csv_dir / "experiment_history.csv"

    @staticmethod
    def results_to_dataframe(results: Sequence[SimulationResult]) -> pd.DataFrame:
        """Convert SimulationResult objects to a DataFrame with the standard schema."""
        if not results:
            return pd.DataFrame(columns=CSV_COLUMNS)
        rows = [res.to_csv_row() for res in results]
        return pd.DataFrame(rows, columns=CSV_COLUMNS)

    def run_configurations(
        self,
        trace: MemoryTrace,
        configs: Sequence[CacheConfig],
        save_to_history: bool = True,
        on_config_complete: Optional[
            Callable[[int, int, SimulationResult], None]
        ] = None,
    ) -> List[SimulationResult]:
        """Run multiple cache configurations against the exact same MemoryTrace."""
        results: List[SimulationResult] = []
        total = len(configs)
        for idx, cfg in enumerate(configs, start=1):
            sim = CacheSimulator(cfg)
            res = sim.run(
                trace.accesses,
                workload_name=trace.workload_name,
                input_size=trace.input_size,
                total_hint=trace.total_accesses,
            )
            results.append(res)
            if on_config_complete is not None:
                on_config_complete(idx, total, res)

        if save_to_history and results:
            self.append_to_history(self.results_to_dataframe(results))
        return results

    @staticmethod
    def build_capacity_sweep(base_config: CacheConfig) -> List[CacheConfig]:
        """Vary cache capacity across 1 KB .. 16 KB keeping other settings fixed."""
        return [
            CacheConfig(
                capacity_bytes=cap,
                block_size_bytes=base_config.block_size_bytes,
                organization=base_config.organization,
                associativity=base_config.associativity,
                replacement_policy=base_config.replacement_policy,
                random_seed=base_config.random_seed,
            )
            for cap in VALID_CAPACITIES_BYTES
        ]

    @staticmethod
    def build_block_size_sweep(base_config: CacheConfig) -> List[CacheConfig]:
        """Vary block size across 16 B, 32 B, 64 B keeping other settings fixed."""
        return [
            CacheConfig(
                capacity_bytes=base_config.capacity_bytes,
                block_size_bytes=bs,
                organization=base_config.organization,
                associativity=base_config.associativity,
                replacement_policy=base_config.replacement_policy,
                random_seed=base_config.random_seed,
            )
            for bs in VALID_BLOCK_SIZES_BYTES
        ]

    @staticmethod
    def build_associativity_sweep(base_config: CacheConfig) -> List[CacheConfig]:
        """Vary organization & associativity: Direct Mapped, 2/4/8-way SA, Fully Assoc."""
        policy = base_config.replacement_policy or "LRU"
        configs: List[CacheConfig] = [
            CacheConfig(
                capacity_bytes=base_config.capacity_bytes,
                block_size_bytes=base_config.block_size_bytes,
                organization="Direct Mapped",
                associativity=1,
                replacement_policy=None,
            )
        ]
        for assoc in VALID_ASSOCIATIVITIES:
            configs.append(
                CacheConfig(
                    capacity_bytes=base_config.capacity_bytes,
                    block_size_bytes=base_config.block_size_bytes,
                    organization="Set Associative",
                    associativity=assoc,
                    replacement_policy=policy,
                    random_seed=base_config.random_seed,
                )
            )
        configs.append(
            CacheConfig(
                capacity_bytes=base_config.capacity_bytes,
                block_size_bytes=base_config.block_size_bytes,
                organization="Fully Associative",
                replacement_policy=policy,
                random_seed=base_config.random_seed,
            )
        )
        return configs

    @staticmethod
    def build_policy_sweep(base_config: CacheConfig) -> List[CacheConfig]:
        """Vary replacement policy across LRU, FIFO, and Random."""
        org = base_config.organization
        assoc = base_config.associativity
        if org == "Direct Mapped":
            # Direct-mapped caches have no replacement choice; test 4-way SA instead
            org = "Set Associative"
            assoc = 4
        return [
            CacheConfig(
                capacity_bytes=base_config.capacity_bytes,
                block_size_bytes=base_config.block_size_bytes,
                organization=org,
                associativity=assoc,
                replacement_policy=policy,
                random_seed=base_config.random_seed,
            )
            for policy in SUPPORTED_POLICIES
        ]

    @staticmethod
    def build_comprehensive_sweep(
        capacities: Iterable[int] = (1024, 4096, 16384),
        block_sizes: Iterable[int] = (16, 32, 64),
        policy: str = "LRU",
    ) -> List[CacheConfig]:
        """Build a multi-dimensional sweep across capacities, block sizes, and orgs."""
        configs: List[CacheConfig] = []
        for cap in capacities:
            for bs in block_sizes:
                configs.append(
                    CacheConfig(
                        capacity_bytes=cap,
                        block_size_bytes=bs,
                        organization="Direct Mapped",
                    )
                )
                for assoc in (2, 4):
                    configs.append(
                        CacheConfig(
                            capacity_bytes=cap,
                            block_size_bytes=bs,
                            organization="Set Associative",
                            associativity=assoc,
                            replacement_policy=policy,
                        )
                    )
        return configs

    def export_csv(
        self,
        df: pd.DataFrame,
        filename: Optional[str] = None,
    ) -> Path:
        """Export experimental results DataFrame to a CSV file in results/csv/."""
        if df.empty:
            raise ValueError("Cannot export empty results to CSV.")
        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"experiment_{stamp}.csv"
        if not filename.lower().endswith(".csv"):
            filename = f"{filename}.csv"
        out_path = self.csv_dir / filename
        df[CSV_COLUMNS].to_csv(out_path, index=False)
        return out_path

    def append_to_history(self, df: pd.DataFrame) -> Path:
        """Append new rows to the persistent experiment_history.csv."""
        if df.empty:
            return self.history_path
        ordered = df[CSV_COLUMNS]
        write_header = not self.history_path.exists()
        ordered.to_csv(
            self.history_path,
            mode="a",
            header=write_header,
            index=False,
        )
        return self.history_path

    def load_history(self) -> pd.DataFrame:
        """Load recorded experiment history from CSV."""
        if not self.history_path.exists():
            return pd.DataFrame(columns=CSV_COLUMNS)
        df = pd.read_csv(self.history_path)
        for col in CSV_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[CSV_COLUMNS]

    def list_csv_files(self) -> List[Path]:
        """List all CSV files saved in results/csv/."""
        return sorted(self.csv_dir.glob("*.csv"))

    def list_graph_files(self) -> List[Path]:
        """List all PNG graph files saved in results/graphs/."""
        return sorted(self.graphs_dir.glob("*.png"))

    # ------------------------------------------------------------------
    # Matplotlib Graph Generators
    # ------------------------------------------------------------------

    def _prepare_plot_df(self, df: pd.DataFrame, max_rows: int = 16) -> pd.DataFrame:
        if df.empty:
            raise ValueError("No simulation data available for graphing.")
        subset = df.tail(max_rows).copy().reset_index(drop=True)
        subset["Config Label"] = subset.apply(_short_config_label, axis=1)
        return subset

    def plot_hit_vs_miss(
        self,
        df: pd.DataFrame,
        filename: str = "01_hit_vs_miss_comparison.png",
    ) -> Path:
        """Generate grouped bar chart comparing Cache Hits vs Cache Misses."""
        data = self._prepare_plot_df(df)
        x = range(len(data))
        width = 0.38

        fig, ax = plt.subplots(figsize=(11, 5.5))
        bars_hit = ax.bar(
            [i - width / 2 for i in x],
            data["Cache Hits"],
            width=width,
            label="Cache Hits",
            color="#2ecc71",
        )
        bars_miss = ax.bar(
            [i + width / 2 for i in x],
            data["Cache Misses"],
            width=width,
            label="Cache Misses",
            color="#e74c3c",
        )

        ax.set_title("Cache Hits vs Cache Misses Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Memory Access Count")
        ax.set_xticks(list(x))
        ax.set_xticklabels(data["Config Label"], rotation=30, ha="right", fontsize=8)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar in list(bars_hit) + list(bars_miss):
            height = bar.get_height()
            ax.annotate(
                f"{int(height):,}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

        fig.tight_layout()
        out_path = self.graphs_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_hit_rate(
        self,
        df: pd.DataFrame,
        filename: str = "02_hit_rate_comparison.png",
    ) -> Path:
        """Generate bar chart comparing Hit Rate (%) across configurations."""
        data = self._prepare_plot_df(df)
        rates = data["Hit Rate"].astype(float) * 100.0

        fig, ax = plt.subplots(figsize=(11, 5.2))
        bars = ax.bar(data["Config Label"], rates, color="#3498db")
        ax.set_title("Cache Hit Rate Comparison (%)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Hit Rate (%)")
        ax.set_ylim(0, 108)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        out_path = self.graphs_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_miss_rate(
        self,
        df: pd.DataFrame,
        filename: str = "03_miss_rate_comparison.png",
    ) -> Path:
        """Generate bar chart comparing Miss Rate (%) across configurations."""
        data = self._prepare_plot_df(df)
        rates = data["Miss Rate"].astype(float) * 100.0

        fig, ax = plt.subplots(figsize=(11, 5.2))
        bars = ax.bar(data["Config Label"], rates, color="#e67e22")
        ax.set_title("Cache Miss Rate Comparison (%)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Miss Rate (%)")
        ax.set_ylim(0, 108)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        out_path = self.graphs_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def _plot_dimension_comparison(
        self,
        df: pd.DataFrame,
        group_col: str,
        order_key: Optional[Callable[[str], int]],
        title: str,
        xlabel: str,
        filename: str,
    ) -> Path:
        if df.empty:
            raise ValueError("No simulation data available for graphing.")

        grouped = (
            df.groupby(group_col, dropna=False)[["Hit Rate", "Miss Rate"]]
            .mean()
            .reset_index()
        )
        if order_key is not None:
            grouped["_sort"] = grouped[group_col].astype(str).map(order_key)
            grouped = grouped.sort_values("_sort").drop(columns=["_sort"])

        labels = grouped[group_col].astype(str).tolist()
        hit_pct = (grouped["Hit Rate"].astype(float) * 100.0).tolist()
        miss_pct = (grouped["Miss Rate"].astype(float) * 100.0).tolist()

        fig, ax = plt.subplots(figsize=(9, 5))
        x = list(range(len(labels)))
        ax.plot(x, hit_pct, marker="o", linewidth=2.2, color="#2ecc71", label="Hit Rate (%)")
        ax.plot(x, miss_pct, marker="s", linewidth=2.2, color="#e74c3c", label="Miss Rate (%)")

        for idx, (hr, mr) in enumerate(zip(hit_pct, miss_pct)):
            ax.annotate(f"{hr:.1f}%", (idx, hr), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
            ax.annotate(f"{mr:.1f}%", (idx, mr), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(-5, 110)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        out_path = self.graphs_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_capacity_comparison(
        self,
        df: pd.DataFrame,
        filename: str = "04_cache_capacity_comparison.png",
    ) -> Path:
        """Generate Cache Capacity comparison chart."""
        def _cap_key(label: str) -> int:
            digits = "".join(ch for ch in label if ch.isdigit())
            return int(digits) if digits else 0

        return self._plot_dimension_comparison(
            df=df,
            group_col="Cache Capacity",
            order_key=_cap_key,
            title="Cache Capacity Impact on Hit & Miss Rates",
            xlabel="Cache Capacity",
            filename=filename,
        )

    def plot_block_size_comparison(
        self,
        df: pd.DataFrame,
        filename: str = "05_block_size_comparison.png",
    ) -> Path:
        """Generate Block Size comparison chart."""
        def _bs_key(label: str) -> int:
            digits = "".join(ch for ch in label if ch.isdigit())
            return int(digits) if digits else 0

        return self._plot_dimension_comparison(
            df=df,
            group_col="Block Size",
            order_key=_bs_key,
            title="Block Size Impact on Hit & Miss Rates",
            xlabel="Block Size",
            filename=filename,
        )

    def plot_associativity_comparison(
        self,
        df: pd.DataFrame,
        filename: str = "06_associativity_comparison.png",
    ) -> Path:
        """Generate Associativity comparison chart."""
        def _assoc_key(label: str) -> int:
            if "Full" in label:
                return 999999
            digits = "".join(ch for ch in label if ch.isdigit())
            return int(digits) if digits else 0

        return self._plot_dimension_comparison(
            df=df,
            group_col="Associativity",
            order_key=_assoc_key,
            title="Associativity Impact on Hit & Miss Rates",
            xlabel="Associativity",
            filename=filename,
        )

    def plot_policy_comparison(
        self,
        df: pd.DataFrame,
        filename: str = "07_replacement_policy_comparison.png",
    ) -> Path:
        """Generate Replacement Policy comparison chart."""
        if df.empty:
            raise ValueError("No simulation data available for graphing.")

        grouped = (
            df.groupby("Replacement Policy", dropna=False)[["Hit Rate", "Miss Rate"]]
            .mean()
            .reset_index()
        )
        labels = grouped["Replacement Policy"].astype(str).tolist()
        hit_pct = grouped["Hit Rate"].astype(float) * 100.0
        miss_pct = grouped["Miss Rate"].astype(float) * 100.0
        x = list(range(len(labels)))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars_h = ax.bar([i - width / 2 for i in x], hit_pct, width=width, label="Hit Rate (%)", color="#2ecc71")
        bars_m = ax.bar([i + width / 2 for i in x], miss_pct, width=width, label="Miss Rate (%)", color="#e74c3c")

        for bar in list(bars_h) + list(bars_m):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax.set_title("Replacement Policy Comparison", fontsize=13, fontweight="bold")
        ax.set_xlabel("Replacement Policy")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 110)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        out_path = self.graphs_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def generate_all_graphs(self, df: pd.DataFrame) -> List[Path]:
        """Generate all 7 required performance graphs and return their file paths."""
        return [
            self.plot_hit_vs_miss(df),
            self.plot_hit_rate(df),
            self.plot_miss_rate(df),
            self.plot_capacity_comparison(df),
            self.plot_block_size_comparison(df),
            self.plot_associativity_comparison(df),
            self.plot_policy_comparison(df),
        ]

    @staticmethod
    def open_graph(path: Path) -> bool:
        """Attempt to open a saved graph image with the OS default viewer."""
        if not path.exists():
            return False
        system = platform.system()
        try:
            if system == "Windows":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif system == "Darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
            return True
        except OSError:
            return False
