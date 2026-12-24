"""SRAM-CIM tile service and whole-request scheduling for cached prefill."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess

from .frontend.dma import cim_frame_ends
from .frontend.prefill import MAX_PREFIX, GroupTrace, Profile, service, visible

ROWS = 1024
LENGTHS = (131072, 262144, 524288, MAX_PREFIX)


def check_length(profile: Profile, length: int) -> None:
    """Lite reuses the continuous H32 scan at two lengths outside the historical sweep."""
    lengths = LENGTHS
    if profile.continuous and profile.name == "mistral":
        lengths = (32768, 65536, *lengths)
    if type(length) is not int or length not in lengths:
        raise ValueError(f"Unsupported prefill length {length!r}")


def compare_throughput(*, prepare_us: float, index_us: float, consumer_us: float,
                       native_rows_s: float, estimated_us: float) -> dict[str, float]:
    """Compare one simulated request with the measured native completion rate.

    Estimate native throughput independently from three serial stage medians.
    The Andante interval already includes conversion, overlap and dispatch.
    """
    if not all(type(x) in (int, float) and isfinite(x) and x > 0
               for x in (prepare_us, index_us, consumer_us, native_rows_s, estimated_us)):
        raise ValueError("Expected positive finite durations and measured throughput")
    estimate = ROWS * 1e6 / (prepare_us + index_us + consumer_us)
    projected = ROWS * 1e6 / estimated_us
    error = 100 * (estimate / native_rows_s - 1)
    return dict(estimate_rows_s=estimate, error_pct=error, absolute_error_pct=abs(error),
                andante_rows_s=projected, speedup=projected / native_rows_s)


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


# Bytes per stored KV record, main heads, passes per logical KV visit.
# The latter reflect the pinned consumer's head grouping. They do not imply misses.
_PAYLOAD = {"csa": (584, 64, 2), "glm": (528, 64, 1), "ernie": (1152, 64, 4),
            "kimi": (1152, 96, 3), "mistral": (656, 64, 1),
            "ax": (656, 64, 1), "dots_bf": (1152, 128, 4)}


def preload(sectors: int, latency: int, credits: int) -> int:
    """Issue one Q sector per edge. Handoff at e restores a credit at e+1."""
    if sectors <= 0 or latency <= 0 or credits <= 0:
        raise ValueError("Invalid preload")
    idle = ((sectors - 1) // credits) * max(0, latency + 1 - credits)
    return sectors + idle + latency + 1  # Last FIFO write before the first K issue.


def tiles(profile: Profile, length: int, visits: list[int], board: Board,
          ends: tuple[int, ...], *, traces: list[GroupTrace],
          split_ii: int | None = 1) -> tuple[list[tuple], dict]:
    """Charge each tile through writer retirement. The scheduler joins the request once."""
    r = profile.rows
    check_length(profile, length)
    if len(visits) != ROWS // r or len(traces) != len(visits):
        raise ValueError("Expected one visit count and group trace for every tile")
    if board.credits != 136:
        raise ValueError("Direct fill reserves four complete groups")
    item, heads, passes = _PAYLOAD[profile.name]
    # BF16-equivalent Q and output, with explicit CSA LSE. Payload proxy only.
    qdim = 512 if profile.name in ("csa", "glm") else 576
    main_io = r * heads * (2 * (qdim + 512) + 4 * (profile.name == "csa"))
    latency = board.dram_cycles
    if profile.continuous and ends[:2] != cim_frame_ends(profile, 1, latency, board.credits):
        raise ValueError("Direct-fill startup does not match the continuous service")
    records = []
    groups = merges = kv_bytes = stops = drain = 0
    for i, (count, trace) in enumerate(zip(visits, traces, strict=True)):
        if type(count) is not int or count <= 0:
            raise ValueError("Invalid gather footprint")
        n = length - ROWS + i * r + 1
        bounds = [visible(profile, x, x // 4 if profile.name == "csa" else None)
                  for x in range(n, n + r)]
        s = service(profile, bounds, trace=trace, split_ii=split_ii)
        if len(ends) <= s.groups:
            raise ValueError("Direct-fill schedule does not cover the requested prefix")
        # A gap can move a watermark crossing ahead of the next launch.
        # With uninterrupted service, selector stops shift all later dots
        # by exactly their duration. The burst timer freezes on the stop
        # edge and the prefetched first key survives (continuous_halves).
        if ends[s.groups] - ends[1] != (s.groups - 1) * s.frame_cycles:
            raise ValueError("Group trace assumes consecutive key groups between pauses")
        groups += s.groups
        stops += s.stall_cycles
        drain += s.drain_cycles
        merges += s.final_merges + s.regular_merges
        q = preload(s.query_bytes // 32, latency, board.credits)
        body = board.launch + q + ends[s.groups] + 1 + s.stall_cycles
        # Pipeline tail, end command, row checks, scalar read/send for each ID.
        export = profile.tail_cycles + 1 + r + 2 * r * profile.k
        retirement = export + s.drain_cycles + latency
        producer = s.query_bytes + 1088 * s.groups + s.output_bytes
        payload = count * passes * item
        kv_bytes += payload
        consumer = main_io + payload + s.output_bytes
        records.append((body, retirement, producer, consumer))
    totals = dict(groups=groups, merges=merges, key_bytes=groups * 1088, kv_bytes=kv_bytes,
                  stop_cycles=stops, drain_cycles=drain, dma_wait=0,
                  scan_offer_bytes=sum(t[2] for t in records),
                  consumer_offer_bytes=sum(t[3] for t in records))
    return records, totals


@dataclass(frozen=True)
class Delivery:
    """External traffic fractions, native preparation and request completion."""
    scan: float
    gather: float
    join_cycles: int
    prepare_us: float = 0
    prepare_bytes: float = 0

    def __post_init__(self) -> None:
        if (type(self.join_cycles) is not int or self.join_cycles <= 0
                or not all(isfinite(v) and v >= 0 for v in (self.prepare_us, self.prepare_bytes))
                or (self.prepare_bytes and not self.prepare_us)
                or not 0 <= self.scan <= 1 or not 0 <= self.gather <= 1):
            raise ValueError("Invalid delivery scenario")


def _parts(profile: Profile) -> int:
    # Each modeled head partition makes one logical KV pass.
    return _PAYLOAD[profile.name][2]


def service_waves(profile: Profile, sms: int) -> int:
    return ceil(ROWS * _parts(profile) / sms)


@dataclass(frozen=True)
class Grid:
    """Measured grid service, retiring ID stores and optional arbitration bounds.

    The caller supplies physical Main L2 bytes and scan *read* bytes per tile.
    External fractions in Delivery exclude the separately retired ID stores.
    Nonzero query_bytes selects V8. The scan fraction then applies to K only.
    The per_source switch weights aggregate L2 grants by active source counts.
    private_ports gives each client its own links for an ideal overlap control.
    extra_main_reads is a sensitivity in bytes per fully exposed Main grid.
    Exposure starts with concurrent scan reads and can persist until grid exit.
    The heap record uses wire version 10 with parallel clear and eight write windows.
    """
    id_bytes: int
    ack_cycles: int
    priority: int = 0
    query_bytes: int = 0
    per_source: bool = False
    private_ports: bool = False
    extra_main_reads: float = 0.
    persist: bool = False
    heap: bool = False

    def __post_init__(self) -> None:
        if (any(type(v) is not int for v in (self.id_bytes, self.ack_cycles, self.priority, self.query_bytes))
                or type(self.per_source) is not bool or self.query_bytes < 0 or self.query_bytes % 32
                or type(self.private_ports) is not bool or type(self.persist) is not bool
                or type(self.extra_main_reads) not in (int, float)
                or not isfinite(self.extra_main_reads) or self.extra_main_reads < 0
                or ((self.private_ports or self.priority) and self.extra_main_reads)
                or ((self.per_source or self.private_ports or self.extra_main_reads) and not self.query_bytes)
                or type(self.heap) is not bool or (self.heap and not self.query_bytes)
                or self.id_bytes <= 0 or self.id_bytes % 4 or self.ack_cycles < 1
                or self.priority not in range(3)):
            raise ValueError("Invalid export or grid arbitration")


def simulate(engine: Path, board: Board, profile: Profile, records: list[tuple],
             rest_us: float, *, batch: int, overlap: bool, warm: int, epochs: int,
             delivery: Delivery, consumer_scale: float = 1,
             engine_args: tuple[str, ...] = (), batch_barrier: bool = False,
             grid: Grid | None = None) -> dict:
    """V6 prepares the complete finite batch before any indexer starts.

    With grid.heap enabled the scheduler expects eight full rows per tile. The
    frontend must check the causal bounds and charge all eight sorts in
    publication. Only the ID export intervals reserve write bandwidth.
    The tile body includes launch + max(Q preload, 2K clear) before K.
    The header keeps Q service separate so clear advances during Q stalls.
    """
    mhz = board.mhz
    ntiles = ROWS // profile.rows
    if batch_barrier and (warm != 0 or epochs != 1):
        raise ValueError("A batch barrier requires one finite batch")
    if len(records) != ntiles:
        raise ValueError("A prefill request must contain exactly 1024 rows")
    if grid and (not batch_barrier or delivery.prepare_us or consumer_scale != 1
                 or grid.id_bytes != profile.rows * profile.k * 4
                 or grid.ack_cycles != board.dram_cycles):
        raise ValueError("Grid service needs a prepared batch, exact ID export and an unscaled measured grid")
    service_cycles = rest_us * mhz * consumer_scale
    if not grid:
        service_cycles /= service_waves(profile, board.sms)
    version = (8 if grid.query_bytes else 7) if grid else (6 if batch_barrier else 4)
    if grid and (grid.private_ports or grid.extra_main_reads):
        version = 9  # Sensitivity record. Leave the V7 and V8 input streams intact.
    if grid and grid.heap:
        if (profile.rows != 8 or profile.k not in (512, 2048)
                or profile.heads not in (8, 16, 32, 64)
                or grid.query_bytes != 8 * max(32, profile.heads) * 72):
            raise ValueError("Heap publication needs an eight-row prepared grid with Q reads")
        version = 10
    header = (version, board.sms, batch, ntiles, profile.rows, _parts(profile), int(overlap),
              warm, epochs, service_cycles, board.l2_gbps * 1000 / mhz, board.dram_gbps * 1000 / mhz,
              delivery.scan, delivery.gather, ntiles, delivery.prepare_us * mhz,
              delivery.prepare_bytes, board.sms, delivery.join_cycles)
    if grid:
        header += (grid.id_bytes, grid.ack_cycles, grid.priority)
        if grid.query_bytes:
            q = preload(grid.query_bytes // 32, board.dram_cycles, board.credits)
            header += (board.launch, q, grid.query_bytes, int(grid.per_source))
            if version >= 9:
                header += (int(grid.private_ports), grid.extra_main_reads, int(grid.persist))
    data = "\n".join(" ".join(map(str, row)) for row in (header, *records)) + "\n"
    proc = subprocess.run([str(engine), "prefill", *engine_args], input=data,
                          text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    result = json.loads(proc.stdout)
    if (result["completed_rows"] < batch * ROWS * epochs or result["cycles"] <= 0
            or (not overlap and result["concurrent_cycles"] != 0)
            or result["joins"] < batch * (warm + epochs)
            or result["peak_slots"] > batch * ntiles or result["peak_scans"] > board.sms):
        raise RuntimeError("Invalid scheduling result")
    result["rows_per_s"] = result["completed_rows"] * mhz * 1e6 / result["cycles"]
    return result
