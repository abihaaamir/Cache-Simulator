"""Entry point for the Configurable Cache Simulator CLI application."""

from __future__ import annotations

from pathlib import Path

from cli.menu import CacheSimulatorCLI


def main() -> None:
    """Launch the interactive Configurable Cache Simulator CLI."""
    project_root = Path(__file__).resolve().parent
    cli = CacheSimulatorCLI(results_dir=project_root / "results")
    cli.run()


if __name__ == "__main__":
    main()
