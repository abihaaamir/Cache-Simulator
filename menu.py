"""Main interactive CLI menu controller for the Configurable Cache Simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from cli.configuration import (
    WorkloadSelection,
    configure_cache_interactive,
    select_workload_interactive,
)
from cli.display import (
    console,
    display_main_menu,
    display_status_summary,
    display_trace_sample,
)
from cli.statistics import display_comparison_table, display_simulation_statistics
from experiments.experiment_runner import ExperimentRunner
from simulator.cache import CacheConfig
from simulator.cache_simulator import CacheSimulator, SimulationResult
from trace_generator.generator import MemoryTrace, TraceGenerator


@dataclass
class SimulatorState:
    """Mutable CLI session state."""

    config: CacheConfig = field(
        default_factory=lambda: CacheConfig(
            capacity_bytes=4096,
            block_size_bytes=32,
            organization="Set Associative",
            associativity=4,
            replacement_policy="LRU",
        )
    )
    selected_workload: Optional[WorkloadSelection] = None
    active_trace: Optional[MemoryTrace] = None
    last_result: Optional[SimulationResult] = None
    session_results: List[SimulationResult] = field(default_factory=list)
    last_batch_df: Optional[pd.DataFrame] = None
    runner: ExperimentRunner = field(default_factory=lambda: ExperimentRunner("results"))


class CacheSimulatorCLI:
    """Interactive menu-driven CLI application."""

    def __init__(self, results_dir: Path | str = "results") -> None:
        self.state = SimulatorState(runner=ExperimentRunner(results_dir))

    def run(self) -> None:
        """Start the interactive menu loop."""
        while True:
            display_main_menu()
            display_status_summary(
                config=self.state.config,
                workload_label=(
                    self.state.selected_workload.label
                    if self.state.selected_workload
                    else None
                ),
                active_trace=self.state.active_trace,
                last_result=self.state.last_result,
            )

            choice = Prompt.ask(
                "Select an option",
                choices=[str(i) for i in range(1, 12)],
                show_choices=False,
            )

            try:
                if choice == "1":
                    self.handle_cache_configuration()
                elif choice == "2":
                    self.handle_select_workload()
                elif choice == "3":
                    self.handle_generate_trace()
                elif choice == "4":
                    self.handle_run_simulation()
                elif choice == "5":
                    self.handle_batch_experiments()
                elif choice == "6":
                    self.handle_compare_configurations()
                elif choice == "7":
                    self.handle_view_statistics()
                elif choice == "8":
                    self.handle_view_graphs()
                elif choice == "9":
                    self.handle_export_csv()
                elif choice == "10":
                    self.handle_view_history()
                elif choice == "11":
                    console.print("[bold cyan]Exiting Configurable Cache Simulator. Goodbye![/bold cyan]")
                    break
            except Exception as exc:  # noqa: BLE001
                console.print(f"[bold red]Error:[/bold red] {exc}")

    # ------------------------------------------------------------------
    # Option 1: Cache Configuration
    # ------------------------------------------------------------------
    def handle_cache_configuration(self) -> None:
        self.state.config = configure_cache_interactive()

    # ------------------------------------------------------------------
    # Option 2: Select Memory Workload
    # ------------------------------------------------------------------
    def handle_select_workload(self) -> None:
        self.state.selected_workload = select_workload_interactive()

    # ------------------------------------------------------------------
    # Option 3: Generate Memory Trace (or load saved trace / inspect)
    # ------------------------------------------------------------------
    def handle_generate_trace(self) -> None:
        console.print(Panel("Memory Trace Generator & Inspector", style="bold cyan"))
        action = Prompt.ask(
            "Choose action: [1] Generate from selected workload, [2] Load saved trace, [3] Inspect active trace",
            choices=["1", "2", "3"],
            default="1",
        )

        if action == "1":
            if self.state.selected_workload is None:
                console.print("[yellow]No workload selected yet. Please choose one now.[/yellow]")
                self.state.selected_workload = select_workload_interactive()

            selection = self.state.selected_workload
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                progress.add_task(
                    description=f"Executing {selection.label} and recording memory accesses...",
                    total=None,
                )
                trace = selection.generator_fn(selection.size_value)

            saved_path = TraceGenerator.save_trace(trace, self.state.runner.traces_dir)
            self.state.active_trace = trace
            console.print(
                f"[bold green]Trace generated successfully![/bold green] "
                f"{trace.total_accesses:,} accesses saved to [cyan]{saved_path}[/cyan]."
            )
            if Confirm.ask("Inspect trace sample now?", default=True):
                display_trace_sample(trace, limit=20, offset=0)

        elif action == "2":
            saved_traces = sorted(self.state.runner.traces_dir.glob("*.trace"))
            if not saved_traces:
                console.print("[yellow]No saved traces found in results/traces/.[/yellow]")
                return
            table = Table(title="Saved Trace Files", show_header=True, header_style="bold cyan")
            table.add_column("#", justify="center", style="yellow")
            table.add_column("Filename")
            table.add_column("Size (KB)", justify="right")
            for idx, path in enumerate(saved_traces, start=1):
                table.add_row(str(idx), path.name, f"{path.stat().st_size / 1024:.1f}")
            console.print(table)
            idx_choice = IntPrompt.ask("Select trace number", default=1)
            if not (1 <= idx_choice <= len(saved_traces)):
                console.print("[red]Invalid trace selection.[/red]")
                return
            loaded = TraceGenerator.load_trace(saved_traces[idx_choice - 1])
            self.state.active_trace = loaded
            console.print(
                f"[green]Loaded trace:[/green] {loaded.workload_name} ({loaded.input_size}) "
                f"with {loaded.total_accesses:,} accesses."
            )
            if Confirm.ask("Inspect trace sample now?", default=True):
                display_trace_sample(loaded, limit=20, offset=0)

        else:
            if self.state.active_trace is None:
                console.print("[yellow]No active trace loaded or generated yet.[/yellow]")
                return
            limit = IntPrompt.ask("How many sample rows to display?", default=25)
            offset = IntPrompt.ask("Starting offset?", default=0)
            display_trace_sample(self.state.active_trace, limit=max(1, limit), offset=max(0, offset))

    # ------------------------------------------------------------------
    # Helper: Ensure an active trace is ready
    # ------------------------------------------------------------------
    def _ensure_active_trace(self) -> Optional[MemoryTrace]:
        if self.state.active_trace is not None:
            return self.state.active_trace
        console.print("[yellow]No active memory trace is loaded.[/yellow]")
        if Confirm.ask("Generate a trace now?", default=True):
            self.handle_generate_trace()
        return self.state.active_trace

    # ------------------------------------------------------------------
    # Option 4: Run Cache Simulation
    # ------------------------------------------------------------------
    def handle_run_simulation(self) -> None:
        trace = self._ensure_active_trace()
        if trace is None:
            return

        sim = CacheSimulator(self.state.config)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                f"Simulating {self.state.config.capacity_label} {self.state.config.organization}...",
                total=trace.total_accesses,
            )

            def _on_progress(done: int, _total: Optional[int]) -> None:
                progress.update(task_id, completed=done)

            result = sim.run(
                trace.accesses,
                workload_name=trace.workload_name,
                input_size=trace.input_size,
                total_hint=trace.total_accesses,
                progress_callback=_on_progress,
            )

        self.state.last_result = result
        self.state.session_results.append(result)
        df = self.state.runner.results_to_dataframe([result])
        self.state.runner.append_to_history(df)
        display_simulation_statistics(result)

    # ------------------------------------------------------------------
    # Option 5: Run Batch Experiments
    # ------------------------------------------------------------------
    def handle_batch_experiments(self) -> None:
        trace = self._ensure_active_trace()
        if trace is None:
            return

        console.print(Panel("Batch Experiment Runner (Reusing Active Trace)", style="bold cyan"))
        sweep_table = Table(show_header=True, header_style="bold cyan")
        sweep_table.add_column("Option", justify="center", style="yellow")
        sweep_table.add_column("Experiment Sweep")
        sweep_table.add_column("Description")
        sweep_table.add_row("1", "Cache Capacity Sweep", "Compare 1 KB, 2 KB, 4 KB, 8 KB, 16 KB")
        sweep_table.add_row("2", "Block Size Sweep", "Compare 16 B, 32 B, 64 B")
        sweep_table.add_row("3", "Associativity Sweep", "Direct Mapped, 2/4/8-way SA, Fully Associative")
        sweep_table.add_row("4", "Replacement Policy Sweep", "Compare LRU, FIFO, Random")
        sweep_table.add_row("5", "Comprehensive Sweep", "Capacities × Block Sizes × Organizations")
        console.print(sweep_table)

        choice = Prompt.ask("Select experiment type", choices=["1", "2", "3", "4", "5"], default="1")
        base_cfg = self.state.config

        if choice == "1":
            configs = self.state.runner.build_capacity_sweep(base_cfg)
            prefix = "batch_capacity"
        elif choice == "2":
            configs = self.state.runner.build_block_size_sweep(base_cfg)
            prefix = "batch_block_size"
        elif choice == "3":
            configs = self.state.runner.build_associativity_sweep(base_cfg)
            prefix = "batch_associativity"
        elif choice == "4":
            configs = self.state.runner.build_policy_sweep(base_cfg)
            prefix = "batch_policy"
        else:
            configs = self.state.runner.build_comprehensive_sweep()
            prefix = "batch_comprehensive"

        results: List[SimulationResult] = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                f"Running {len(configs)} configurations on {trace.workload_name}...",
                total=len(configs),
            )

            def _on_cfg(idx: int, _total: int, res: SimulationResult) -> None:
                progress.update(
                    task_id,
                    completed=idx,
                    description=(
                        f"[{idx}/{len(configs)}] {res.config.capacity_label} "
                        f"{res.config.organization} ({res.config.policy_label})"
                    ),
                )

            results = self.state.runner.run_configurations(
                trace=trace,
                configs=configs,
                save_to_history=True,
                on_config_complete=_on_cfg,
            )

        self.state.session_results.extend(results)
        self.state.last_result = results[-1]
        df = self.state.runner.results_to_dataframe(results)
        self.state.last_batch_df = df

        csv_path = self.state.runner.export_csv(df, filename=f"{prefix}_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv")
        display_comparison_table(df, title=f"Batch Experiment Results ({trace.workload_name} — {trace.input_size})")
        console.print(f"[green]Raw CSV saved to:[/green] [cyan]{csv_path}[/cyan]")

        if Confirm.ask("Generate performance graphs for this batch now?", default=True):
            paths = self.state.runner.generate_all_graphs(df)
            console.print(f"[green]Generated {len(paths)} graphs in {self.state.runner.graphs_dir}[/green]")

    # ------------------------------------------------------------------
    # Option 6: Compare Cache Configurations
    # ------------------------------------------------------------------
    def handle_compare_configurations(self) -> None:
        console.print(Panel("Compare Cache Configurations", style="bold cyan"))
        mode = Prompt.ask(
            "Compare: [1] Custom configurations on active trace, [2] Session results, [3] Experiment history",
            choices=["1", "2", "3"],
            default="1",
        )

        if mode == "1":
            trace = self._ensure_active_trace()
            if trace is None:
                return
            count = IntPrompt.ask("How many configurations to compare (2-8)?", default=2)
            count = max(2, min(8, count))
            configs: List[CacheConfig] = []
            for idx in range(1, count + 1):
                console.print(f"\n[bold yellow]--- Configuration {idx} of {count} ---[/bold yellow]")
                configs.append(configure_cache_interactive())

            results = self.state.runner.run_configurations(
                trace=trace,
                configs=configs,
                save_to_history=True,
            )
            self.state.session_results.extend(results)
            self.state.last_result = results[-1]
            df = self.state.runner.results_to_dataframe(results)
            self.state.last_batch_df = df
            display_comparison_table(
                df,
                title=f"Configuration Comparison ({trace.workload_name} — {trace.input_size})",
            )
        elif mode == "2":
            if not self.state.session_results:
                console.print("[yellow]No simulations executed in this session yet.[/yellow]")
                return
            df = self.state.runner.results_to_dataframe(self.state.session_results)
            display_comparison_table(df, title="Current Session Results Comparison")
        else:
            df = self.state.runner.load_history()
            display_comparison_table(df, title="Recorded Experiment History Comparison")

    # ------------------------------------------------------------------
    # Option 7: View Simulation Statistics
    # ------------------------------------------------------------------
    def handle_view_statistics(self) -> None:
        if self.state.last_result is None and not self.state.session_results:
            history_df = self.state.runner.load_history()
            if history_df.empty:
                console.print("[yellow]No simulation statistics available yet. Run a simulation first.[/yellow]")
                return
            display_comparison_table(history_df.tail(10), title="Latest Recorded Experiment Statistics")
            return

        if len(self.state.session_results) <= 1 and self.state.last_result is not None:
            display_simulation_statistics(self.state.last_result)
            return

        df = self.state.runner.results_to_dataframe(self.state.session_results)
        display_comparison_table(df, title="Session Simulation Runs")
        idx = IntPrompt.ask(
            "Select run # to inspect detailed statistics",
            default=len(self.state.session_results),
        )
        if 1 <= idx <= len(self.state.session_results):
            display_simulation_statistics(self.state.session_results[idx - 1])
        else:
            console.print("[red]Invalid run number.[/red]")

    # ------------------------------------------------------------------
    # Option 8: View Performance Graphs
    # ------------------------------------------------------------------
    def _select_plot_dataframe(self) -> Optional[pd.DataFrame]:
        sources: List[tuple[str, pd.DataFrame]] = []
        if self.state.last_batch_df is not None and not self.state.last_batch_df.empty:
            sources.append(("Latest Batch / Comparison Results", self.state.last_batch_df))
        if self.state.session_results:
            sources.append(
                (
                    "All Current Session Results",
                    self.state.runner.results_to_dataframe(self.state.session_results),
                )
            )
        history_df = self.state.runner.load_history()
        if not history_df.empty:
            sources.append(("Full Experiment History (CSV)", history_df))

        if not sources:
            console.print("[yellow]No simulation data available. Run a simulation or batch experiment first.[/yellow]")
            return None

        if len(sources) == 1:
            return sources[0][1]

        table = Table(title="Select Data Source for Graphs", show_header=True, header_style="bold cyan")
        table.add_column("#", justify="center", style="yellow")
        table.add_column("Data Source")
        table.add_column("Rows", justify="right")
        for idx, (label, df) in enumerate(sources, start=1):
            table.add_row(str(idx), label, str(len(df)))
        console.print(table)
        choice = IntPrompt.ask("Choose data source", default=1)
        if 1 <= choice <= len(sources):
            return sources[choice - 1][1]
        console.print("[red]Invalid selection.[/red]")
        return None

    def handle_view_graphs(self) -> None:
        console.print(Panel("Performance Graph Generator & Viewer", style="bold cyan"))
        df = self._select_plot_dataframe()
        if df is None:
            return

        graph_menu = Table(show_header=True, header_style="bold cyan")
        graph_menu.add_column("Option", justify="center", style="yellow")
        graph_menu.add_column("Graph Type")
        graph_menu.add_row("1", "Hit vs Miss Comparison")
        graph_menu.add_row("2", "Hit Rate Comparison")
        graph_menu.add_row("3", "Miss Rate Comparison")
        graph_menu.add_row("4", "Cache Capacity Comparison")
        graph_menu.add_row("5", "Block Size Comparison")
        graph_menu.add_row("6", "Associativity Comparison")
        graph_menu.add_row("7", "Replacement Policy Comparison")
        graph_menu.add_row("8", "Generate All 7 Graphs")
        console.print(graph_menu)

        choice = Prompt.ask(
            "Select graph to generate",
            choices=[str(i) for i in range(1, 9)],
            default="8",
        )

        generated: List[Path] = []
        if choice == "1":
            generated.append(self.state.runner.plot_hit_vs_miss(df))
        elif choice == "2":
            generated.append(self.state.runner.plot_hit_rate(df))
        elif choice == "3":
            generated.append(self.state.runner.plot_miss_rate(df))
        elif choice == "4":
            generated.append(self.state.runner.plot_capacity_comparison(df))
        elif choice == "5":
            generated.append(self.state.runner.plot_block_size_comparison(df))
        elif choice == "6":
            generated.append(self.state.runner.plot_associativity_comparison(df))
        elif choice == "7":
            generated.append(self.state.runner.plot_policy_comparison(df))
        else:
            generated = self.state.runner.generate_all_graphs(df)

        for path in generated:
            console.print(f"[green]Saved graph:[/green] [cyan]{path}[/cyan]")

        if generated and Confirm.ask("Open saved graph in default viewer?", default=False):
            target = generated[0]
            if len(generated) > 1:
                idx = IntPrompt.ask(
                    f"Which graph # to open (1-{len(generated)})?",
                    default=1,
                )
                if 1 <= idx <= len(generated):
                    target = generated[idx - 1]
            if not self.state.runner.open_graph(target):
                console.print(f"[yellow]Could not auto-open image; view it manually at {target}[/yellow]")

    # ------------------------------------------------------------------
    # Option 9: Export Results to CSV
    # ------------------------------------------------------------------
    def handle_export_csv(self) -> None:
        console.print(Panel("Export Results to CSV", style="bold cyan"))
        df = self._select_plot_dataframe()
        if df is None:
            return
        custom_name = Prompt.ask(
            "Enter output CSV filename (leave blank for timestamped name)",
            default="",
        ).strip()
        out_path = self.state.runner.export_csv(df, filename=custom_name or None)
        console.print(f"[bold green]Exported {len(df)} rows to:[/bold green] [cyan]{out_path}[/cyan]")

    # ------------------------------------------------------------------
    # Option 10: View Experiment History
    # ------------------------------------------------------------------
    def handle_view_history(self) -> None:
        console.print(Panel("Experiment History", style="bold cyan"))
        history_df = self.state.runner.load_history()
        if history_df.empty:
            console.print("[yellow]No experiment history recorded yet.[/yellow]")
            return

        display_comparison_table(history_df, title="Recorded Experiment History")

        sub_action = Prompt.ask(
            "History action: [1] View row statistics, [2] Compare filtered rows, "
            "[3] Export history to CSV, [4] Generate graphs from history, [5] Back",
            choices=["1", "2", "3", "4", "5"],
            default="5",
        )
        if sub_action == "1":
            row_num = IntPrompt.ask(
                f"Enter row # (1-{len(history_df)})",
                default=len(history_df),
            )
            if 1 <= row_num <= len(history_df):
                row = history_df.iloc[row_num - 1]
                detail = Table(title=f"History Row #{row_num}", show_header=True, header_style="bold cyan")
                detail.add_column("Field", style="bold")
                detail.add_column("Value")
                for col in history_df.columns:
                    val = row[col]
                    if col in ("Hit Rate", "Miss Rate"):
                        detail.add_row(col, f"{float(val):.6f} ({float(val) * 100:.2f}%)")
                    else:
                        detail.add_row(col, str(val))
                console.print(detail)
        elif sub_action == "2":
            workload_filter = Prompt.ask(
                "Filter by workload substring (leave blank for all)",
                default="",
            ).strip()
            filtered = (
                history_df[
                    history_df["Workload Name"]
                    .astype(str)
                    .str.contains(workload_filter, case=False, na=False)
                ]
                if workload_filter
                else history_df
            )
            display_comparison_table(filtered, title="Filtered History Comparison")
        elif sub_action == "3":
            custom_name = Prompt.ask("CSV filename", default="history_export.csv").strip()
            out_path = self.state.runner.export_csv(history_df, filename=custom_name or None)
            console.print(f"[green]Exported history to:[/green] [cyan]{out_path}[/cyan]")
        elif sub_action == "4":
            paths = self.state.runner.generate_all_graphs(history_df)
            for path in paths:
                console.print(f"[green]Generated graph:[/green] [cyan]{path}[/cyan]")
