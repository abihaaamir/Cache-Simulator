"""Rich statistics and comparison tables for simulation results."""

from __future__ import annotations

import pandas as pd
from rich.panel import Panel
from rich.table import Table

from cli.display import console
from simulator.cache_simulator import SimulationResult


def display_simulation_statistics(result: SimulationResult) -> None:
    """Display full statistics for a single simulation using Rich panels and tables."""
    result.verify_invariant()

    cfg = result.config
    stats_table = Table(
        title="Cache Simulation Statistics",
        show_header=True,
        header_style="bold cyan",
    )
    stats_table.add_column("Metric", style="bold white")
    stats_table.add_column("Value", justify="right", style="bold")

    stats_table.add_row("Workload", f"{result.workload_name} ({result.input_size})")
    stats_table.add_row(
        "Cache Configuration",
        f"{cfg.capacity_label} | {cfg.block_size_bytes} B | "
        f"{cfg.organization} ({cfg.associativity_label}) | {cfg.policy_label}",
    )
    stats_table.add_row("Number of Sets", f"{cfg.num_sets:,}")
    stats_table.add_section()
    stats_table.add_row("Total Memory Accesses", f"[cyan]{result.total_accesses:,}[/cyan]")
    stats_table.add_row("Cache Hits", f"[green]{result.hits:,}[/green]")
    stats_table.add_row("Cache Misses", f"[red]{result.misses:,}[/red]")
    stats_table.add_row(
        "Hit Rate",
        f"[green]{result.hit_rate:.6f} ({result.hit_rate * 100:.2f}%)[/green]",
    )
    stats_table.add_row(
        "Miss Rate",
        f"[red]{result.miss_rate:.6f} ({result.miss_rate * 100:.2f}%)[/red]",
    )
    stats_table.add_section()
    stats_table.add_row("Read Hits / Read Misses", f"{result.read_hits:,} / {result.read_misses:,}")
    stats_table.add_row("Write Hits / Write Misses", f"{result.write_hits:,} / {result.write_misses:,}")
    stats_table.add_row("Block Evictions", f"{result.evictions:,}")
    stats_table.add_row(
        "Invariant Check",
        f"[green]Hits + Misses = {result.hits + result.misses:,} == Total Accesses[/green]",
    )

    console.print(Panel(stats_table, border_style="green"))


def display_comparison_table(
    df: pd.DataFrame,
    title: str = "Cache Configuration Comparison",
) -> None:
    """Display multiple simulation records in a Rich comparison table."""
    if df.empty:
        console.print("[yellow]No simulation records available to display.[/yellow]")
        return

    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Workload", style="white")
    table.add_column("Input Size", style="white", no_wrap=True)
    table.add_column("Capacity", justify="right", no_wrap=True)
    table.add_column("Block", justify="right", no_wrap=True)
    table.add_column("Organization", no_wrap=True)
    table.add_column("Assoc", justify="right", no_wrap=True)
    table.add_column("Policy", no_wrap=True)
    table.add_column("Hits", justify="right", style="green", no_wrap=True)
    table.add_column("Misses", justify="right", style="red", no_wrap=True)
    table.add_column("Hit Rate", justify="right", style="bold green", no_wrap=True)
    table.add_column("Miss Rate", justify="right", style="bold red", no_wrap=True)

    best_hit_rate = float(df["Hit Rate"].astype(float).max())

    for idx, row in df.reset_index(drop=True).iterrows():
        hr = float(row["Hit Rate"])
        mr = float(row["Miss Rate"])
        hr_str = f"{hr * 100:.2f}%"
        if abs(hr - best_hit_rate) < 1e-9 and len(df) > 1:
            hr_str = f"[bold bright_green]* {hr_str}[/bold bright_green]"

        table.add_row(
            str(idx + 1),
            str(row["Workload Name"]),
            str(row["Input Size"]),
            str(row["Cache Capacity"]),
            str(row["Block Size"]),
            str(row["Cache Organization"]),
            str(row["Associativity"]),
            str(row["Replacement Policy"]),
            f"{int(row['Cache Hits']):,}",
            f"{int(row['Cache Misses']):,}",
            hr_str,
            f"{mr * 100:.2f}%",
        )

    console.print(table)
