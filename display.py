"""Rich terminal display helpers, banners, menus, and trace inspection."""

from __future__ import annotations

from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from simulator.cache import CacheConfig
from simulator.cache_simulator import SimulationResult
from trace_generator.generator import MemoryTrace

console = Console()


def display_banner() -> None:
    """Print the required application header banner."""
    banner_text = (
        "==========================================\n"
        "       CONFIGURABLE CACHE SIMULATOR\n"
        "=========================================="
    )
    console.print(Text(banner_text, style="bold cyan"))


def display_status_summary(
    config: CacheConfig,
    workload_label: Optional[str],
    active_trace: Optional[MemoryTrace],
    last_result: Optional[SimulationResult],
) -> None:
    """Display current active cache config, workload, trace, and last result."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold yellow", no_wrap=True)
    table.add_column(style="white")

    cfg_summary = (
        f"{config.capacity_label} | Block {config.block_size_bytes} B | "
        f"{config.organization} ({config.associativity_label}) | "
        f"Sets: {config.num_sets} | Policy: {config.policy_label}"
    )
    table.add_row("Active Cache:", cfg_summary)
    table.add_row("Selected Workload:", workload_label or "[dim]None selected[/dim]")

    if active_trace is not None:
        trace_info = (
            f"{active_trace.workload_name} ({active_trace.input_size}) "
            f"— {active_trace.total_accesses:,} accesses"
        )
        if active_trace.file_path is not None:
            trace_info += f" [dim]({active_trace.file_path.name})[/dim]"
    else:
        trace_info = "[dim]No trace generated/loaded yet[/dim]"
    table.add_row("Active Trace:", trace_info)

    if last_result is not None:
        res_info = (
            f"Hits: {last_result.hits:,} | Misses: {last_result.misses:,} | "
            f"Hit Rate: {last_result.hit_rate * 100:.2f}% | "
            f"Miss Rate: {last_result.miss_rate * 100:.2f}%"
        )
    else:
        res_info = "[dim]No simulation run yet[/dim]"
    table.add_row("Last Simulation:", res_info)

    console.print(Panel(table, title="Session Status", border_style="blue"))


def display_main_menu() -> None:
    """Print the 11-option main CLI menu."""
    console.print()
    display_banner()
    console.print()
    menu_lines = [
        "1. Cache Configuration",
        "2. Select Memory Workload",
        "3. Generate Memory Trace",
        "4. Run Cache Simulation",
        "5. Run Batch Experiments",
        "6. Compare Cache Configurations",
        "7. View Simulation Statistics",
        "8. View Performance Graphs",
        "9. Export Results to CSV",
        "10. View Experiment History",
        "11. Exit",
    ]
    for line in menu_lines:
        console.print(f"[bold white]{line}[/bold white]")
    console.print()


def display_trace_sample(trace: MemoryTrace, limit: int = 25, offset: int = 0) -> None:
    """Render trace metadata and a sample table of hexadecimal accesses."""
    meta = Table(title="Trace Metadata", show_header=True, header_style="bold cyan")
    meta.add_column("Property", style="bold")
    meta.add_column("Value")
    meta.add_row("Workload Name", trace.workload_name)
    meta.add_row("Input Size", trace.input_size)
    meta.add_row("Total Accesses", f"{trace.total_accesses:,}")
    meta.add_row("Trace File", str(trace.file_path) if trace.file_path else "In-memory")
    for region_name, (base, count, elem_size) in trace.regions.items():
        end_addr = base + (count * elem_size) - 1
        meta.add_row(
            f"Region: {region_name}",
            f"0x{base:08X} .. 0x{end_addr:08X} ({count:,} × {elem_size} B)",
        )
    console.print(meta)

    samples = trace.sample(limit=limit, offset=offset)
    sample_table = Table(
        title=f"Memory Trace Sample (rows {offset}..{offset + len(samples) - 1})",
        show_header=True,
        header_style="bold magenta",
    )
    sample_table.add_column("#", justify="right", style="dim")
    sample_table.add_column("Operation", justify="center")
    sample_table.add_column("Hex Address", style="cyan")

    for idx, op, hex_addr in samples:
        op_styled = "[green]READ (R)[/green]" if op == "R" else "[yellow]WRITE (W)[/yellow]"
        sample_table.add_row(str(idx), op_styled, hex_addr)

    console.print(sample_table)
