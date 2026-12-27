"""Reusable simulated-address memory trace generator and file loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


@dataclass
class MemoryTrace:
    """Represents a generated or loaded sequence of memory accesses."""

    workload_name: str
    input_size: str
    accesses: List[Tuple[str, int]] = field(default_factory=list)
    regions: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    file_path: Optional[Path] = None

    @property
    def total_accesses(self) -> int:
        """Total number of recorded memory accesses."""
        return len(self.accesses)

    def sample(self, limit: int = 20, offset: int = 0) -> List[Tuple[int, str, str]]:
        """Return a slice of trace entries formatted as (index, op, hex_address)."""
        end = min(len(self.accesses), offset + limit)
        return [
            (idx, op, f"0x{addr:08X}")
            for idx, (op, addr) in enumerate(self.accesses[offset:end], start=offset)
        ]


class TraceGenerator:
    """Generates simulated byte-addressed memory traces during workload execution.

    Each data structure is assigned a non-overlapping, page-aligned virtual
    address region starting from ``base_start`` (default 0x10000000).
    """

    def __init__(self, base_start: int = 0x10000000) -> None:
        self._next_base = base_start
        self._regions: Dict[str, Tuple[int, int, int]] = {}
        self._accesses: List[Tuple[str, int]] = []

    def allocate_region(
        self,
        name: str,
        num_elements: int,
        element_size: int,
        alignment: int = 4096,
    ) -> int:
        """Allocate a non-overlapping simulated address range for a data structure.

        Args:
            name: Descriptive identifier for the structure (e.g., "Matrix_A").
            num_elements: Number of elements/slots in the structure.
            element_size: Size of each element/slot in bytes.
            alignment: Byte alignment boundary separating regions.

        Returns:
            Base simulated byte address for the allocated region.
        """
        if num_elements <= 0 or element_size <= 0:
            raise ValueError("num_elements and element_size must be positive.")
        if alignment <= 0:
            raise ValueError("alignment must be positive.")

        if self._next_base % alignment != 0:
            self._next_base = ((self._next_base // alignment) + 1) * alignment

        base_address = self._next_base
        total_bytes = num_elements * element_size
        aligned_span = ((total_bytes + alignment - 1) // alignment) * alignment
        self._next_base = base_address + max(aligned_span, alignment)
        self._regions[name] = (base_address, num_elements, element_size)
        return base_address

    @staticmethod
    def element_address(base_address: int, index: int, element_size: int) -> int:
        """Compute Address(A[i]) = Base Address + (i × Element Size)."""
        if index < 0:
            raise ValueError(f"Element index must be non-negative, got {index}.")
        return base_address + (index * element_size)

    def record_read(self, address: int) -> None:
        """Record a memory read at ``address``."""
        self._accesses.append(("R", address))

    def record_write(self, address: int) -> None:
        """Record a memory write at ``address``."""
        self._accesses.append(("W", address))

    def build_trace(self, workload_name: str, input_size: str) -> MemoryTrace:
        """Finalize and return a MemoryTrace from recorded accesses."""
        return MemoryTrace(
            workload_name=workload_name,
            input_size=input_size,
            accesses=list(self._accesses),
            regions=dict(self._regions),
        )

    @staticmethod
    def save_trace(
        trace: MemoryTrace,
        output_dir: Path | str,
        filename: Optional[str] = None,
    ) -> Path:
        """Save a MemoryTrace to disk with hexadecimal addresses."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if filename is None:
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", trace.workload_name).strip("_")
            safe_size = re.sub(r"[^A-Za-z0-9_-]+", "_", trace.input_size).strip("_")
            filename = f"{safe_name}_{safe_size}.trace"

        file_path = out_path / filename
        lines: List[str] = [
            f"# Workload: {trace.workload_name}",
            f"# Input Size: {trace.input_size}",
            f"# Total Accesses: {trace.total_accesses}",
        ]
        for region_name, (base, count, elem_size) in trace.regions.items():
            lines.append(
                f"# Region {region_name}: base=0x{base:08X}, "
                f"elements={count}, element_size={elem_size}"
            )

        for op, addr in trace.accesses:
            lines.append(f"{op} 0x{addr:08X}")

        file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        trace.file_path = file_path
        return file_path

    @staticmethod
    def load_trace(file_path: Path | str) -> MemoryTrace:
        """Load a previously saved hexadecimal memory trace file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Trace file not found: {path}")

        workload_name = path.stem
        input_size = "Unknown"
        regions: Dict[str, Tuple[int, int, int]] = {}
        accesses: List[Tuple[str, int]] = []

        region_pattern = re.compile(
            r"^# Region (.+?): base=0x([0-9A-Fa-f]+), elements=(\d+), element_size=(\d+)$"
        )

        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if line.startswith("# Workload:"):
                        workload_name = line.split(":", 1)[1].strip()
                    elif line.startswith("# Input Size:"):
                        input_size = line.split(":", 1)[1].strip()
                    else:
                        match = region_pattern.match(line)
                        if match:
                            r_name, r_base, r_elems, r_size = match.groups()
                            regions[r_name] = (
                                int(r_base, 16),
                                int(r_elems),
                                int(r_size),
                            )
                    continue

                parts = line.split()
                if len(parts) == 2:
                    op, addr_str = parts[0].upper(), parts[1]
                    accesses.append((op, int(addr_str, 16)))
                elif len(parts) == 1:
                    accesses.append(("R", int(parts[0], 16)))
                else:
                    raise ValueError(f"Malformed trace line: {raw_line!r}")

        return MemoryTrace(
            workload_name=workload_name,
            input_size=input_size,
            accesses=accesses,
            regions=regions,
            file_path=path,
        )
