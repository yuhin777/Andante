"""Conditional prepared-prefill service. The caller supplies all board measurements."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess

from .frontend.dma import cim_frame_ends, dma_reference
from .frontend.prefill import GroupTrace, Profile, TAIL, service, visible
from .predict import ensure_engine_binary

ROWS = 1024
LENGTHS = (131072, 262144, 524288)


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


@dataclass(frozen=True)
class Demand:
    """Counts of physical KV records across a tile, separating the two CSA pools."""
    distinct: int
    visits: int


@dataclass(frozen=True)
class Scenario:
    name: str
    cold: bool = False
    consumer_scale: float = 1
    credit_divisor: int = 1
    visibility_scale: int = 1
    mhz: float | None = None


def interpolate(anchors: dict, length: int) -> dict[str, float]:
    """Two endpoints, zero workload-specific adjustments, no extrapolation."""
    lo, _, hi = LENGTHS
    if set(anchors) != {str(lo), str(hi)} or not lo <= length <= hi:
        raise ValueError("Require endpoint services and an in-range query")
    result = {}
    for key in ("index_us", "rest_us"):
        a, b = (anchors[str(x)][key] for x in (lo, hi))
        if not (isfinite(a) and isfinite(b) and min(a, b) > 0):
            raise ValueError("Invalid service measurement")
        result[key] = a + (b - a) * ((length - lo) / (hi - lo))
    result["total_us"] = result["index_us"] + result["rest_us"]
    return result


def frame_ends(profile: Profile, groups: int, latency: int, credits: int) -> tuple[int, ...]:
    """Replay the longest contiguous scan once. Earlier groups never see later replies."""
    if profile.cim:
        return cim_frame_ends(profile, groups, latency, credits)
    starts = []
    ref = dma_reference(profile, groups, latency=latency, credits=credits, starts=starts)
    frame = profile.rows * profile.heads
    if (len(starts) != groups or ref.accepted != groups * 34 or ref.max_fifo > 4
            or ref.peak_outstanding > credits or ref.cycles != starts[-1] + frame):
        raise ValueError("Inconsistent DMA replay")
    return (0, *(start + frame for start in starts))


# Bytes per stored KV record, main heads, effective passes for the cold stress.
# The latter reflect the pinned consumer's head grouping. They do not imply misses.
_PAYLOAD = {"csa": (584, 64, 2), "glm": (528, 64, 1), "ernie": (1152, 64, 4),
            "kimi": (1152, 96, 3), "mistral": (656, 64, 1)}


def preload(sectors: int, latency: int, credits: int) -> int:
    """Issue one Q sector per edge. Handoff at e restores a credit at e+1."""
    if sectors <= 0 or latency <= 0 or credits <= 0:
        raise ValueError("Invalid preload")
    idle = ((sectors - 1) // credits) * max(0, latency + 1 - credits)
    return sectors + idle + latency + 1  # Last FIFO write before the first K issue.


def tiles(profile: Profile, length: int, demand: list[Demand], board: Board,
          scenario: Scenario, ends: tuple[int, ...], *, appends: list[int] | None = None,
          traces: list[GroupTrace] | None = None, join: bool = False,
          split_ii: int | None = 1) -> tuple[list[tuple], dict]:
    """One immutable request. Aggregate offers drive contention, never an extra solo delay."""
    r, h = profile.rows, profile.heads
    if length not in LENGTHS or len(demand) != ROWS // r:
        raise ValueError("Incomplete request")
    if appends is not None and len(appends) != ROWS:
        raise ValueError("Incomplete append trace")
    if traces is not None and len(traces) != len(demand):
        raise ValueError("Expected a group trace for every tile")
    if join and not profile.cim:
        raise ValueError("Request join requires the CIM schedule")
    if profile.cim and (board.credits != 136 or scenario.credit_divisor != 1):
        raise ValueError("Direct fill reserves four complete groups")
    item, heads, passes = _PAYLOAD[profile.name]
    # BF16-equivalent Q and output, with explicit CSA LSE. Payload proxy only.
    qdim = 512 if profile.name in ("csa", "glm") else 576
    main_io = r * heads * (2 * (qdim + 512) + 4 * (profile.name == "csa"))
    latency = board.dram_cycles if scenario.cold else board.l2_cycles
    records = []
    groups = bubbles = merges = kv_bytes = 0
    stops = drain = wait_cycles = 0
    for i, kv in enumerate(demand):
        if not 0 < kv.distinct <= kv.visits:
            raise ValueError("Invalid gather footprint")
        n = length - ROWS + i * r + 1
        s = service(profile, [visible(profile, x, x // 4 if profile.name == "csa" else None)
                              for x in range(n, n + r)],
                    trace=None if traces is None else traces[i],
                    appends=None if appends is None else appends[i*r:(i+1)*r], split_ii=split_ii)
        groups += s.groups
        wait = ends[s.groups] - ends[1] - (s.groups - 1) * s.frame_cycles
        if traces is not None and wait:
            # A gap can move a watermark crossing ahead of the next launch.
            # It needs a new replay with the delayed issue edges.
            raise ValueError("Group trace assumes consecutive key groups between pauses")
        if profile.cim:
            wait_cycles += wait
            stops += s.stall_cycles
            drain += s.drain_cycles
        else:
            bubbles += wait // s.frame_cycles
        merges += s.final_merges + s.regular_merges
        # Charge setup once per tile. The descriptor is passed by value.
        q = preload(s.query_bytes // 32, latency, board.credits // scenario.credit_divisor)
        body = board.launch + q + ends[s.groups]
        if profile.cim:
            # Keep the entire no-stop DMA wait even when a drain could hide it.
            body += 1 + s.stall_cycles
            # Pipeline tail, end command, row checks, scalar read/send for each ID.
            export = TAIL + 1 + 8 + 2 * r * profile.k
        else:
            export = 31 + 15 * (h // 16) + s.output_bytes // 32
        # A joined tile owes only store visibility. No tile status line is
        # written or read. Charge the completion event once in the scheduler.
        visibility = latency * scenario.visibility_scale
        retirement = export + s.drain_cycles + (visibility if join else 2 * visibility + 1)
        status = 0 if join else 32
        producer = s.query_bytes + 1088 * s.groups + s.output_bytes + status
        records_read = kv.visits * passes if scenario.cold else kv.distinct
        kv_bytes += records_read * item
        consumer = main_io + records_read * item + s.output_bytes + status
        records.append((body, retirement, producer, consumer))
    totals = dict(groups=groups, bubbles=bubbles, merges=merges,
                  scan_offer_bytes=sum(t[2] for t in records),
                  consumer_offer_bytes=sum(t[3] for t in records))
    if profile.cim:
        totals.update(key_bytes=groups * 1088, kv_bytes=kv_bytes, stop_cycles=stops,
                      drain_cycles=drain, dma_wait=wait_cycles)
    return records, totals


@dataclass(frozen=True)
class Delivery:
    """Separate external traffic shares, consumer batch and service assumptions."""
    scan: float
    gather: float
    ready_rows: int = 128
    fit_solo_waves: bool = False
    request_local: bool = False
    prepare_us: float = 0
    prepare_bytes: float = 0
    producers: int | None = None
    join_cycles: int = 0

    def __post_init__(self) -> None:
        if (type(self.join_cycles) is not int or self.join_cycles < 0
                or (self.join_cycles and (not self.request_local or self.ready_rows != ROWS))
                or type(self.request_local) is not bool
                or not all(isfinite(v) and v >= 0 for v in (self.prepare_us, self.prepare_bytes))
                or (self.producers is not None and (not self.request_local
                    or type(self.producers) is not int or self.producers <= 0))
                or (self.prepare_us and not self.request_local)
                or (self.prepare_bytes and not self.prepare_us)
                or not 0 <= self.scan <= 1 or not 0 <= self.gather <= 1
                or type(self.ready_rows) is not int or self.ready_rows < 1
                or ROWS % self.ready_rows):
            raise ValueError("Invalid delivery scenario")


def _parts(profile: Profile) -> int:
    # The E7 row-major consumer groups Kimi's three 32-head CTAs by row.
    if profile.cim and profile.name == "kimi":
        return 3
    return {"csa": 2, "ernie": 4}.get(profile.name, 1)


def service_waves(profile: Profile, sms: int, fit_solo: bool) -> float:
    waves = ROWS * _parts(profile) / sms
    return ceil(waves) if fit_solo else waves


def simulate(engine: Path, board: Board, scenario: Scenario, profile: Profile,
             records: list[tuple], rest_us: float, *, batch: int, overlap: bool,
             warm: int, epochs: int, delivery: Delivery | None = None) -> dict:
    """Equal-duration CTA equivalents. Successful release and ready main inputs only."""
    mhz = board.mhz if scenario.mhz is None else scenario.mhz
    parts = _parts(profile)
    # Use the measured per-row capacity, retaining a partial last wave as a
    # conservative penalty. All heads and mapping costs are bundled in rest_us.
    if len(records) * profile.rows != ROWS:
        raise ValueError("A prefill request must contain exactly 1024 rows")
    waves = service_waves(profile, board.sms, bool(delivery and delivery.fit_solo_waves))
    service_cycles = rest_us * mhz * scenario.consumer_scale / waves
    version = 1 if delivery is None else (3 if delivery.request_local else 2)
    if delivery and delivery.join_cycles:
        if not profile.cim or delivery.producers not in (None, board.sms):
            raise ValueError("Request join requires every SM")
        version = 4
    header = (version, board.sms, batch, len(records), profile.rows, parts, int(overlap), warm,
              epochs, service_cycles, board.l2_gbps * 1000 / mhz, board.dram_gbps * 1000 / mhz,
              delivery.scan if delivery else int(scenario.cold))
    if delivery:
        if delivery.ready_rows % profile.rows:
            raise ValueError("Consumer groups must contain whole tiles")
        header += (delivery.gather, delivery.ready_rows // profile.rows)
        if delivery.request_local:
            header += (delivery.prepare_us * mhz, delivery.prepare_bytes, delivery.producers or board.sms)
            if version == 4:
                header += (delivery.join_cycles,)
    data = "\n".join(" ".join(map(str, row)) for row in (header, *records)) + "\n"
    proc = subprocess.run([str(ensure_engine_binary(engine)), "prefill"], input=data,
                          text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    result = json.loads(proc.stdout)
    slot_limit = batch * len(records) if version >= 3 else board.sms * (1 + overlap)
    if (result["completed_rows"] < batch * ROWS * epochs or result["cycles"] <= 0
            or (not overlap and result["concurrent_cycles"] != 0)
            or (version == 4 and result["joins"] < batch * (warm + epochs))
            or result["peak_slots"] > slot_limit):
        raise RuntimeError("Invalid scheduling result")
    result["rows_per_s"] = result["completed_rows"] * mhz * 1e6 / result["cycles"]
    return result
