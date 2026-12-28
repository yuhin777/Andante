"""SRAM-CIM tile service and whole-request scheduling for cached prefill."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import subprocess

from .frontend.prefill import MAX_PREFIX, Profile, _check_profile

ROWS = 1024
LENGTHS = (131072, 262144, 524288, MAX_PREFIX)


def check_length(profile: Profile, length: int) -> None:
    """Lite reuses the continuous H32 scan at two lengths outside the historical sweep."""
    _check_profile(profile)
    lengths = LENGTHS
    if profile.name == "mistral":
        lengths = (32768, 65536, *lengths)
    if type(length) is not int or length not in lengths:
        raise ValueError(f"Unsupported prefill length {length!r}")


@dataclass(frozen=True)
class Board:
    sms: int
    mhz: float
    launch: int
    grid_launch: int
    credits: int
    l2_cycles: int
    dram_cycles: int
    l2_gbps: float
    dram_gbps: float

    def __post_init__(self) -> None:
        if (any(not isfinite(v) or v <= 0 for v in vars(self).values())
                or self.l2_cycles > self.dram_cycles or self.l2_gbps < self.dram_gbps
                or any(type(x) is not int for x in (self.sms, self.launch, self.grid_launch,
                       self.credits, self.l2_cycles, self.dram_cycles))):
            raise ValueError("Invalid service profile")


def preload(sectors: int, latency: int, credits: int) -> int:
    """Issue one Q sector per edge. Handoff at e restores a credit at e+1."""
    if sectors <= 0 or latency <= 0 or credits <= 0:
        raise ValueError("Invalid preload")
    idle = ((sectors - 1) // credits) * max(0, latency + 1 - credits)
    return sectors + idle + latency + 1  # Last FIFO write before the first K issue.


@dataclass(frozen=True)
class Grid:
    """Shared-heap geometry for one eight-row tile."""

    id_bytes: int
    ack_cycles: int
    query_bytes: int


def simulate(engine: Path, board: Board, profile: Profile, records: list[tuple],
             rest_us: float, *, batch: int, overlap: bool, join_cycles: int,
             engine_args: tuple[str, ...], grid: Grid) -> dict:
    """Replay one prepared batch from first dispatch through the final reader.

    Each tile contributes body cycles, publication cycles and scan read bytes.
    The engine obtains Main traffic directly from the authenticated KV maps.
    """
    _check_profile(profile)
    ntiles = ROWS // profile.rows
    if (len(records) != ntiles or any(len(row) != 3 for row in records)
            or board.sms != 170 or board.credits != 136
            or type(batch) is not int or not 1 <= batch <= 16 or type(overlap) is not bool
            or type(join_cycles) is not int or join_cycles <= 0
            or not isfinite(rest_us) or rest_us <= 0):
        raise ValueError("Expected a finite prepared batch of 1 to 16 requests on 170 SMs")
    if (grid.id_bytes != profile.rows * profile.k * 4
            or grid.ack_cycles != board.dram_cycles
            or grid.query_bytes != profile.rows * profile.heads * 72):
        raise ValueError("Grid does not match the heap, writer or query geometry")
    q = preload(grid.query_bytes // 32, board.dram_cycles, board.credits)
    header = (batch, int(overlap), rest_us * board.mhz, board.l2_gbps * 1000 / board.mhz,
              board.dram_gbps * 1000 / board.mhz, join_cycles, grid.id_bytes, grid.ack_cycles,
              board.launch, q, grid.query_bytes)
    data = "\n".join(" ".join(map(str, row)) for row in (header, *records)) + "\n"
    proc = subprocess.run([str(engine), "prefill", *engine_args], input=data,
                          text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    result = json.loads(proc.stdout)
    if (result["completed_rows"] != batch * ROWS or result["cycles"] <= 0
            or (not overlap and result["concurrent_cycles"] != 0)
            or result["joins"] != batch or result["admissions"] != batch * ntiles
            or result["peak_slots"] > batch * ntiles or result["peak_scans"] > board.sms):
        raise RuntimeError("Invalid scheduling result")
    result["rows_per_s"] = result["completed_rows"] * board.mhz * 1e6 / result["cycles"]
    return result
