"""Synthetic board profiles, execution plan fixtures and hand-derived expectations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..ir.lower import lower
from ..ir.profile import PROFILE_SCHEMA


@dataclass(frozen=True)
class FixtureCase:
    """One test fixture with (plan, profile) and hand-derived reference expectations."""

    name: str
    plan: dict[str, Any]
    profile: dict[str, Any]
    expected: dict[str, Any] | None
    expected_error: str | None = None


def _entry(value: Any, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, "source": "assumption", "evidence": ""}


def make_profile(
    *,
    core_mhz: int = 1000,
    sms: int = 2,
    partitions_per_sm: int = 4,
    warp_size: int = 32,
    max_threads_per_block: int = 128,
    max_blocks_per_sm: int = 4,
    max_warps_per_sm: int = 8,
    regs_per_sm: int = 16384,
    max_regs_per_thread: int = 64,
    reg_alloc_unit: int = 256,
    smem_per_sm: int = 16384,
    smem_per_block_optin: int = 16384,
    smem_reserved_per_block: int = 0,
    smem_alloc_unit: int = 128,
    barriers_per_cta: int = 4,
    grid_launch_cycles: int = 0,
    cta_launch_cycles: int = 0,
    cta_dispatch_q16: int = 8192,
    issue_per_partition: int = 1,
    barrier_release_cycles: int = 0,
    barrier_cycles_per_warp: int = 0,
    graph_launch_cycles: int = 0,
    arbitration: str = "oldest",
    units: dict[str, dict[str, Any]] | None = None,
    l2_mhz: int = 1000,
    dram_mhz: int = 1000,
    l2_partitions: int = 4,
    l2_sets: int = 4,
    l2_ways: int = 2,
    l2_mshrs: int = 4,
    l2_merge_limit: int = 4,
    l2_lookup_queue: int = 4,
    l2_hash: str = "linear",
    dram_channels: int = 1,
    rop_cycles: int = 1,
    return_cycles: int = 1,
    dram_latency_q16: int = 10 * 65536,
    dram_service_q16: int = 2 * 65536,
    sm_sector_q16: int = 16384,
    sm_line_q16: int = 0,
    sm_queue_sectors: int = 32,
    l2_writeback_entries: int = 16,
    dram_banks: int = 1,
    dram_row_bytes: int = 256,
    dram_row_miss_q16: int = 0,
    dram_row_window: int = 0,
) -> dict[str, Any]:
    """Build a synthetic andante.sm120.profile.v3 profile with source='assumption'."""
    if units is None:
        units = {"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 1}}
    return {
        "schema": PROFILE_SCHEMA,
        "core_mhz": _entry(core_mhz, "MHz"),
        "sms": _entry(sms, "count"),
        "partitions_per_sm": _entry(partitions_per_sm, "count"),
        "warp_size": _entry(warp_size, "threads"),
        "max_threads_per_block": _entry(max_threads_per_block, "threads"),
        "max_blocks_per_sm": _entry(max_blocks_per_sm, "count"),
        "max_warps_per_sm": _entry(max_warps_per_sm, "count"),
        "regs_per_sm": _entry(regs_per_sm, "registers"),
        "max_regs_per_thread": _entry(max_regs_per_thread, "registers"),
        "reg_alloc_unit": _entry(reg_alloc_unit, "registers"),
        "smem_per_sm": _entry(smem_per_sm, "bytes"),
        "smem_per_block_optin": _entry(smem_per_block_optin, "bytes"),
        "smem_reserved_per_block": _entry(smem_reserved_per_block, "bytes"),
        "smem_alloc_unit": _entry(smem_alloc_unit, "bytes"),
        "barriers_per_cta": _entry(barriers_per_cta, "count"),
        "grid_launch_cycles": _entry(grid_launch_cycles, "cycles"),
        "cta_launch_cycles": _entry(cta_launch_cycles, "cycles"),
        "cta_dispatch_q16": _entry(cta_dispatch_q16, "q16_cycles"),
        "issue_per_partition": _entry(issue_per_partition, "count"),
        "barrier_release_cycles": _entry(barrier_release_cycles, "cycles"),
        "barrier_cycles_per_warp": _entry(barrier_cycles_per_warp, "cycles"),
        "graph_launch_cycles": _entry(graph_launch_cycles, "cycles"),
        "arbitration": _entry(arbitration, "policy"),
        "units": _entry(units, "table"),
        "l2_mhz": _entry(l2_mhz, "MHz"),
        "dram_mhz": _entry(dram_mhz, "MHz"),
        "l2_partitions": _entry(l2_partitions, "count"),
        "l2_sets": _entry(l2_sets, "count"),
        "l2_ways": _entry(l2_ways, "count"),
        "l2_mshrs": _entry(l2_mshrs, "count"),
        "l2_merge_limit": _entry(l2_merge_limit, "count"),
        "l2_lookup_queue": _entry(l2_lookup_queue, "count"),
        "l2_hash": _entry(l2_hash, "policy"),
        "dram_channels": _entry(dram_channels, "count"),
        "rop_cycles": _entry(rop_cycles, "cycles"),
        "return_cycles": _entry(return_cycles, "cycles"),
        "dram_latency_q16": _entry(dram_latency_q16, "q16_cycles"),
        "dram_service_q16": _entry(dram_service_q16, "q16_cycles"),
        "sm_sector_q16": _entry(sm_sector_q16, "q16_cycles"),
        "sm_line_q16": _entry(sm_line_q16, "q16_cycles"),
        "sm_queue_sectors": _entry(sm_queue_sectors, "count"),
        "l2_writeback_entries": _entry(l2_writeback_entries, "count"),
        "dram_banks": _entry(dram_banks, "count"),
        "dram_row_bytes": _entry(dram_row_bytes, "bytes"),
        "dram_row_miss_q16": _entry(dram_row_miss_q16, "q16_cycles"),
        "dram_row_window": _entry(dram_row_window, "count"),
    }


def make_buffer(base: int = 0, nbytes: int = 4096) -> dict[str, int]:
    return {"base": base, "bytes": nbytes}


def make_address(
    *,
    offset: int = 0,
    cta: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "offset": offset,
        "cta": cta,
        "warp": warp,
        "lane": lane,
        "loop": [] if loop is None else list(loop),
    }


def op_issue(
    unit: str = "u0",
    n: int = 1,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {"op": "issue", "unit": unit, "n": n, "after": [] if after is None else list(after), "token": token}


def op_load(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 4,
    lanes: int = 1,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "load",
        "unit": unit,
        "buffer": buffer,
        "bytes": bytes,
        "lanes": lanes,
        "address": make_address() if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_store(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 16,
    lanes: int = 2,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "store",
        "unit": unit,
        "buffer": buffer,
        "bytes": bytes,
        "lanes": lanes,
        "address": make_address(lane=16) if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_wait(tokens: list[str]) -> dict[str, Any]:
    return {"op": "wait", "tokens": list(tokens)}


def op_barrier(bid: int, warps: int) -> dict[str, Any]:
    return {"op": "barrier", "id": bid, "warps": warps}


def op_loop(count: int, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "loop", "count": count, "body": list(body)}


def make_role(warps: int, program: list[dict[str, Any]]) -> dict[str, Any]:
    return {"warps": warps, "program": program}


def make_template(
    *,
    threads: int = 32,
    regs_per_thread: int = 1,
    static_smem: int = 0,
    dynamic_smem: int = 0,
    roles: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "threads": threads,
        "regs_per_thread": regs_per_thread,
        "static_smem": static_smem,
        "dynamic_smem": dynamic_smem,
        "roles": roles,
    }


def make_grid(
    gid: str,
    template: str,
    *,
    stream: int = 0,
    after: list[str] | None = None,
    ctas: int = 1,
) -> dict[str, Any]:
    return {
        "id": gid,
        "stream": stream,
        "after": [] if after is None else list(after),
        "template": template,
        "ctas": ctas,
    }


def make_plan(
    *,
    templates: dict[str, dict[str, Any]],
    grids: list[dict[str, Any]],
    interval: dict[str, bool] | None = None,
    buffers: dict[str, dict[str, int]] | None = None,
    labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "andante.sm120.plan.v3",
        "labels": {} if labels is None else labels,
        "interval": {"graph_launch": False} if interval is None else interval,
        "buffers": {} if buffers is None else buffers,
        "templates": templates,
        "grids": grids,
    }


def lower_fixture(plan: dict[str, Any], profile: dict[str, Any]) -> str:
    """Lower (plan, profile) using model.sm120.ir.lower.lower."""
    return lower(plan, profile)


def _stalls(
    *,
    launch: int = 0,
    issued: int = 0,
    dependency: int = 0,
    barrier: int = 0,
    memory_queue: int = 0,
    unit_busy: int = 0,
    issue_slot: int = 0,
) -> dict[str, int]:
    return {
        "launch": launch,
        "issued": issued,
        "dependency": dependency,
        "barrier": barrier,
        "memory_queue": memory_queue,
        "unit_busy": unit_busy,
        "issue_slot": issue_slot,
    }


def _memory(
    *,
    useful_bytes: int = 0,
    load_sectors: int = 0,
    store_sectors: int = 0,
    l2_hits: int = 0,
    l2_merges: int = 0,
    l2_misses: int = 0,
    retries: int = 0,
    dram_read_sectors: int = 0,
    dram_write_sectors: int = 0,
) -> dict[str, int]:
    return {
        "useful_bytes": useful_bytes,
        "load_sectors": load_sectors,
        "store_sectors": store_sectors,
        "l2_hits": l2_hits,
        "l2_merges": l2_merges,
        "l2_misses": l2_misses,
        "retries": retries,
        "dram_read_sectors": dram_read_sectors,
        "dram_write_sectors": dram_write_sectors,
    }


def _output(
    *,
    cycles: int,
    grids: list[dict[str, int]],
    templates: list[dict[str, Any]],
    ctas_per_sm: list[int],
    peak_resident_ctas: int,
    memory: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "andante.sm120.engine-output.v2",
        "cycles": cycles,
        "grids": grids,
        "templates": templates,
        "ctas_per_sm": ctas_per_sm,
        "peak_resident_ctas": peak_resident_ctas,
        "memory": _memory() if memory is None else memory,
    }


def fixture_two_grids_last_cta_slot() -> FixtureCase:
    """Two independent grids competing for the last CTA slot on a 1-SM, 2-block device.

    Hand derivation (sms=1, max_blocks_per_sm=2, u0: count=1 interval=1 latency=1):
    - T: 32 threads (1 warp), occupancy=2 (limit="blocks"), program=[issue u0 n=2].
    - Cycle 0: g0 CTA 0 takes slot 0 (start=0); g1 CTA 0 takes the last slot 1 (start=0).
      g1 CTA 1 waits because blocks_used==2. Both resident CTAs issue group 1 (issued=2).
    - Cycle 1: both issue group 2 and finish (issued=4).
    - Cycle 2: both retire (g0.end=2, g1.retired=1); resources return at end of cycle 2.
    - Cycle 3: g1 CTA 1 admitted (seq=2), issues group 1 (issued=5).
    - Cycle 4: g1 CTA 1 issues group 2 and finishes (issued=6).
    - Cycle 5: g1 CTA 1 retires (g1.end=5).
    """
    profile = make_profile(sms=1, max_blocks_per_sm=2)
    plan = make_plan(
        labels={"case": "two_grids_last_cta_slot"},
        templates={"T": make_template(roles=[make_role(1, [op_issue("u0", n=2)])])},
        grids=[
            make_grid("g0", "T", stream=0, ctas=1),
            make_grid("g1", "T", stream=1, ctas=2),
        ],
    )
    expected = _output(
        cycles=5,
        grids=[{"start": 0, "end": 2}, {"start": 0, "end": 5}],
        templates=[{"occupancy": 2, "limit": "blocks", "stalls": _stalls(issued=6)}],
        ctas_per_sm=[3],
        peak_resident_ctas=2,
    )
    return FixtureCase("two_grids_last_cta_slot", plan, profile, expected)


def fixture_grid_skip_backfill() -> FixtureCase:
    """Later grid fills the remaining SM warp slot that an earlier grid's CTA cannot fit into.

    Hand derivation (sms=1, max_blocks_per_sm=4, max_warps_per_sm=4):
    - T_small: 32 threads (1 warp), occ=4 ("blocks"), issue u0 n=1.
    - T_big: 64 threads (2 warps), occ=2 ("warps"), issue u0 n=2.
    - Cycle 0: g0 (T_small, 1w) admitted; g1 CTA 0 (T_big, 2w) admitted -> 3/4 warps used.
      g1 CTA 1 (2w) cannot fit; dispatch moves on to g2 (T_small, 1w) which fits (4/4 warps).
      peak_resident_ctas=3. g0 & g2 finish in cycle 0; g1 CTA 0 issues group 1.
    - Cycle 1: g0 & g2 retire (end=1); ledger returns at end of cycle 1. g1 CTA 0 issues group 2, finishes.
    - Cycle 2: g1 CTA 0 retires; g1 CTA 1 admitted, issues group 1.
    - Cycle 3: g1 CTA 1 issues group 2, finishes.
    - Cycle 4: g1 CTA 1 retires (g1.end=4).
    """
    profile = make_profile(sms=1, max_blocks_per_sm=4, max_warps_per_sm=4)
    plan = make_plan(
        labels={"case": "grid_skip_backfill"},
        templates={
            "T_small": make_template(threads=32, roles=[make_role(1, [op_issue("u0", n=1)])]),
            "T_big": make_template(threads=64, roles=[make_role(2, [op_issue("u0", n=2)])]),
        },
        grids=[
            make_grid("g0", "T_small", stream=0, ctas=1),
            make_grid("g1", "T_big", stream=1, ctas=2),
            make_grid("g2", "T_small", stream=2, ctas=1),
        ],
    )
    expected = _output(
        cycles=4,
        grids=[{"start": 0, "end": 1}, {"start": 0, "end": 4}, {"start": 0, "end": 1}],
        templates=[
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2)},
            {"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=8)},
        ],
        ctas_per_sm=[4],
        peak_resident_ctas=3,
    )
    return FixtureCase("grid_skip_backfill", plan, profile, expected)


def fixture_wave_break_small_pair() -> list[FixtureCase]:
    """Wave break with occupancy=1 on N=4 SMs: N-2 (2 CTAs) vs N+2 (6 CTAs).

    Hand derivation (sms=4, max_blocks_per_sm=1, occ=1, program=[issue u0 n=4]):
    - 2 CTAs: dispatched at cycle 0 to SM 0..1; issue at cycles 0..3; retire at cycle 4 -> cycles=4.
    - 6 CTAs: CTAs 0..3 dispatched at cycle 0 to SM 0..3, issue 0..3, retire at cycle 4 (resources free end of 4).
      CTAs 4..5 dispatched at cycle 5 to SM 0..1, issue 5..8, retire at cycle 9 -> cycles=9.
    """
    cases: list[FixtureCase] = []
    for ctas in (2, 6):
        profile = make_profile(sms=4, max_blocks_per_sm=1, cta_dispatch_q16=8192)
        plan = make_plan(
            labels={"case": f"wave_break_4sm_{ctas}"},
            templates={"T": make_template(threads=32, roles=[make_role(1, [op_issue("u0", n=4)])])},
            grids=[make_grid("g0", "T", ctas=ctas)],
        )
        if ctas == 2:
            expected = _output(
                cycles=4,
                grids=[{"start": 0, "end": 4}],
                templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=8)}],
                ctas_per_sm=[1, 1, 0, 0],
                peak_resident_ctas=2,
            )
        else:
            expected = _output(
                cycles=9,
                grids=[{"start": 0, "end": 9}],
                templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=24)}],
                ctas_per_sm=[2, 2, 1, 1],
                peak_resident_ctas=4,
            )
        cases.append(FixtureCase(f"wave_break_4sm_{ctas}ctas", plan, profile, expected))
    return cases


def fixture_wave_break_170sm_pair() -> list[FixtureCase]:
    """Real 170-SM wave break: occupancy=1, single-warp CTAs, 168 vs 172 CTAs.

    Hand derivation (sms=170, max_blocks_per_sm=1, cta_dispatch_q16=256, program=[issue u0 n=4]):
    - 168 CTAs: all 168 admit at cycle 0 (SM 0..167), issue 0..3, retire at cycle 4 -> cycles=4.
    - 172 CTAs: 170 admit at cycle 0 (SM 0..169), issue 0..3, retire at cycle 4;
      remaining 2 admit at cycle 5 (SM 0..1), issue 5..8, retire at cycle 9 -> cycles=9.
    """
    cases: list[FixtureCase] = []
    for ctas in (168, 172):
        profile = make_profile(sms=170, max_blocks_per_sm=1, cta_dispatch_q16=256)
        plan = make_plan(
            labels={"case": f"wave_break_170sm_{ctas}"},
            templates={"T": make_template(threads=32, roles=[make_role(1, [op_issue("u0", n=4)])])},
            grids=[make_grid("g0", "T", ctas=ctas)],
        )
        if ctas == 168:
            expected = _output(
                cycles=4,
                grids=[{"start": 0, "end": 4}],
                templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=168 * 4)}],
                ctas_per_sm=[1] * 168 + [0, 0],
                peak_resident_ctas=168,
            )
        else:
            expected = _output(
                cycles=9,
                grids=[{"start": 0, "end": 9}],
                templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=172 * 4)}],
                ctas_per_sm=[2, 2] + [1] * 168,
                peak_resident_ctas=170,
            )
        cases.append(FixtureCase(f"wave_break_170sm_{ctas}ctas", plan, profile, expected))
    return cases


def fixture_partial_final_warp() -> FixtureCase:
    """Partial final warp: 33 threads -> ceil(33/32)=2 warps, limiting occupancy to 1.

    Hand derivation (sms=1, max_blocks_per_sm=4, max_warps_per_sm=3, partitions_per_sm=4):
    - 33 threads => 2 warps => 3 // 2 = 1 CTA per SM (limit="warps").
    - 2 CTAs execute in 2 waves:
      - CTA 0: admitted cycle 0 (warps on partitions 0, 1); issues at 0, 1; retires at 2.
      - CTA 1: admitted cycle 3 (warps on partitions 1, 2); issues at 3, 4; retires at 5.
    - Total issued = 2 CTAs * 2 warps * 2 ops = 8.
    """
    profile = make_profile(sms=1, max_blocks_per_sm=4, max_warps_per_sm=3, partitions_per_sm=4)
    plan = make_plan(
        labels={"case": "partial_final_warp"},
        templates={"T": make_template(threads=33, roles=[make_role(2, [op_issue("u0", n=2)])])},
        grids=[make_grid("g0", "T", ctas=2)],
    )
    expected = _output(
        cycles=5,
        grids=[{"start": 0, "end": 5}],
        templates=[{"occupancy": 1, "limit": "warps", "stalls": _stalls(issued=8)}],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
    )
    return FixtureCase("partial_final_warp", plan, profile, expected)


def fixture_reg_alloc_rounding() -> FixtureCase:
    """Register allocation rounding drops occupancy from 2 to 1 under per-partition registers.

    Hand derivation (sms=1, partitions_per_sm=2, regs_per_sm=4608 -> 2304/part, reg_alloc_unit=256):
    - threads=64 (2 warps), regs_per_thread=33 -> 33 * 32 = 1056 raw regs/warp.
    - Rounded up to 256: ceil(1056/256)*256 = 1280 regs/warp.
    - Per-partition limit: floor(2 * floor(2304 / 1280) / 2) = 1 CTA
      (whereas unrounded 1056 would yield floor(2 * floor(2304 / 1056) / 2) = 2). limit="regs".
    - 2 CTAs of [issue u0 n=1]:
      - CTA 0 admitted cycle 0 (warps on partitions 0, 1), issues at 0 (issued=2), retires at 1.
      - CTA 1 admitted cycle 2 (warps on partitions 0, 1), issues at 2 (issued=4), retires at 3.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        max_blocks_per_sm=8,
        max_warps_per_sm=8,
        regs_per_sm=4608,
        max_regs_per_thread=64,
        reg_alloc_unit=256,
    )
    plan = make_plan(
        labels={"case": "reg_alloc_rounding"},
        templates={
            "T": make_template(
                threads=64,
                regs_per_thread=33,
                roles=[make_role(2, [op_issue("u0", n=1)])],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    expected = _output(
        cycles=3,
        grids=[{"start": 0, "end": 3}],
        templates=[{"occupancy": 1, "limit": "regs", "stalls": _stalls(issued=4)}],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
    )
    return FixtureCase("reg_alloc_rounding", plan, profile, expected)


def fixture_smem_reserved_occupancy() -> FixtureCase:
    """Driver smem_reserved_per_block pushes CTA smem over half of smem_per_sm.

    Hand derivation (sms=1, smem_per_sm=8192, smem_reserved_per_block=1024, smem_alloc_unit=512):
    - static_smem=3072, dynamic_smem=512 -> requested=3584 <= smem_per_block_optin (8192).
    - Total with reservation = 3584 + 1024 = 4608 (aligned to 512).
    - 8192 // 4608 = 1 CTA (without reservation 8192 // 3584 = 2). limit="smem".
    - 2 CTAs of [issue u0 n=1]: CTA 0 runs cycle 0 -> retires cycle 1; CTA 1 runs cycle 2 -> retires cycle 3.
    """
    profile = make_profile(
        sms=1,
        max_blocks_per_sm=8,
        max_warps_per_sm=8,
        smem_per_sm=8192,
        smem_per_block_optin=8192,
        smem_reserved_per_block=1024,
        smem_alloc_unit=512,
    )
    plan = make_plan(
        labels={"case": "smem_reserved_occupancy"},
        templates={
            "T": make_template(
                threads=32,
                static_smem=3072,
                dynamic_smem=512,
                roles=[make_role(1, [op_issue("u0", n=1)])],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    expected = _output(
        cycles=3,
        grids=[{"start": 0, "end": 3}],
        templates=[{"occupancy": 1, "limit": "smem", "stalls": _stalls(issued=2)}],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
    )
    return FixtureCase("smem_reserved_occupancy", plan, profile, expected)


def fixture_occupancy_tie_break() -> FixtureCase:
    """Occupancy tie-break precedence: blocks > warps > regs > smem, plus zero-smem CTA.

    Hand derivation (sms=1, partitions_per_sm=3, max_blocks_per_sm=4, max_warps_per_sm=6,
    regs_per_sm=3072 -> 1024/part, reg_alloc_unit=256, smem_per_sm=3072, smem_reserved_per_block=0, smem_alloc_unit=512):
    - T_blocks: 1w (6), regs=1 (256/w -> 3*4//1=12), smem=0 -> min(4, 6, 12) = 4 -> "blocks"
    - T_warps:  2w (6//2=3), regs=9 (512/w -> 3*2//2=3), smem=1024 (3) -> min(4, 3, 3, 3) = 3 -> "warps"
    - T_regs:   1w (6), regs=17 (768/w -> 3*1//1=3), smem=1024 (3) -> min(4, 6, 3, 3) = 3 -> "regs"
    - T_smem:   1w (6), regs=1 (12), smem=1536 (2) -> min(4, 6, 12, 2) = 2 -> "smem"
    Four sequential 1-CTA grids on stream 0, each with empty program (runs cycle c, retires c+1):
    - g0: start=0, end=1; g1: start=1, end=2; g2: start=2, end=3; g3: start=3, end=4.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=3,
        max_blocks_per_sm=4,
        max_warps_per_sm=6,
        regs_per_sm=3072,
        reg_alloc_unit=256,
        smem_per_sm=3072,
        smem_per_block_optin=3072,
        smem_reserved_per_block=0,
        smem_alloc_unit=512,
    )
    plan = make_plan(
        labels={"case": "occupancy_tie_break"},
        templates={
            "T_blocks": make_template(threads=32, regs_per_thread=1, static_smem=0, roles=[make_role(1, [])]),
            "T_warps": make_template(threads=64, regs_per_thread=9, static_smem=1024, roles=[make_role(2, [])]),
            "T_regs": make_template(threads=32, regs_per_thread=17, static_smem=1024, roles=[make_role(1, [])]),
            "T_smem": make_template(threads=32, regs_per_thread=1, static_smem=1536, roles=[make_role(1, [])]),
        },
        grids=[
            make_grid("g0", "T_blocks", stream=0),
            make_grid("g1", "T_warps", stream=0),
            make_grid("g2", "T_regs", stream=0),
            make_grid("g3", "T_smem", stream=0),
        ],
    )
    expected = _output(
        cycles=4,
        grids=[
            {"start": 0, "end": 1},
            {"start": 1, "end": 2},
            {"start": 2, "end": 3},
            {"start": 3, "end": 4},
        ],
        templates=[
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls()},
            {"occupancy": 3, "limit": "warps", "stalls": _stalls()},
            {"occupancy": 3, "limit": "regs", "stalls": _stalls()},
            {"occupancy": 2, "limit": "smem", "stalls": _stalls()},
        ],
        ctas_per_sm=[4],
        peak_resident_ctas=1,
    )
    return FixtureCase("occupancy_tie_break", plan, profile, expected)


def fixture_pipelined_unit() -> FixtureCase:
    """Pipelined unit: independent issues every interval=2, dependent use at latency=6.

    Hand derivation (sms=1, partitions_per_sm=1, pipe: count=1 interval=2 latency=6):
    - Program: issue t0; issue t1; issue t2; issue(after=[t0, t1, t2]).
    - Cycle 0: t0 granted (free@2, visible@6) -> issued=1.
    - Cycle 1: t1 sees pipe busy -> unit_busy=1.
    - Cycle 2: t1 granted (free@4, visible@8) -> issued=2.
    - Cycle 3: t2 sees pipe busy -> unit_busy=2.
    - Cycle 4: t2 granted (free@6, visible@10) -> issued=3.
    - Cycles 5..9: final issue waits on [t0, t1, t2] (dependency takes precedence over unit_busy at cycle 5!) -> dependency=5.
    - Cycle 10: t2 visible -> final issue granted, finishes -> issued=4.
    - Cycle 11: CTA retires -> cycles=11.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        units={"pipe": {"scope": "partition", "count": 1, "interval": 2, "latency": 6}},
    )
    plan = make_plan(
        labels={"case": "pipelined_unit"},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_issue("pipe", token="t0"),
                            op_issue("pipe", token="t1"),
                            op_issue("pipe", token="t2"),
                            op_issue("pipe", after=["t0", "t1", "t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=11,
        grids=[{"start": 0, "end": 11}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=5, unit_busy=2)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("pipelined_unit", plan, profile, expected)


def fixture_same_edge_reuse() -> FixtureCase:
    """SM-scoped unit instance becomes free and is reused on the exact t + interval edge.

    Hand derivation (sms=1, partitions_per_sm=2, u: scope="sm" count=1 interval=3 latency=5):
    - Warp 0 (part 0): [issue u -> t0, wait([t0])].
    - Warp 1 (part 1): [issue u].
    - Cycle 0: Warp 0 grants u (free@3, t0@5) -> issued=1. Warp 1 sees u busy -> unit_busy=1.
    - Cycle 1: Warp 0 dependency=1; Warp 1 unit_busy=2.
    - Cycle 2: Warp 0 dependency=2; Warp 1 unit_busy=3.
    - Cycle 3: Phase 1 frees u! Warp 0 dependency=3; Warp 1 reuses u at t+3=3 (issued=2), finishes!
    - Cycle 4: Warp 0 dependency=4.
    - Cycle 5: Phase 1 makes t0 visible; Phase 6 Warp 0 passes wait and finishes (records nothing).
    - Cycle 6: CTA retires -> cycles=6.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        units={"u": {"scope": "sm", "count": 1, "interval": 3, "latency": 5}},
    )
    plan = make_plan(
        labels={"case": "same_edge_reuse"},
        templates={
            "T": make_template(
                threads=64,
                roles=[
                    make_role(1, [op_issue("u", token="t0"), op_wait(["t0"])]),
                    make_role(1, [op_issue("u")]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=6,
        grids=[{"start": 0, "end": 6}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=4, unit_busy=3)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("same_edge_reuse", plan, profile, expected)


def fixture_barrier_subset_and_release() -> FixtureCase:
    """Barrier with subset of warps (only declared participants wait) + release latency.

    Hand derivation (sms=1, partitions_per_sm=4, barrier_release_cycles=2):
    Units: fast (interval=1, latency=1), slow (interval=1, latency=3).
    Template: 96 threads (3 warps):
    - Warp 0: [barrier(0, 2), issue fast]
    - Warp 1: [issue slow -> ts, wait([ts]), barrier(0, 2), issue fast]
    - Warp 2: [issue fast n=2] (non-participant!)
    Trace:
    - Cycle 0: W0 arrives at barrier (barrier=1). W1 issues slow (issued=1, ts@3). W2 issues fast g1 (issued=2).
    - Cycle 1: W0 barrier=2. W1 dependency=1. W2 issues fast g2, finishes (issued=3).
    - Cycle 2: W0 barrier=3. W1 dependency=2.
    - Cycle 3: ts visible! W0 barrier=4. W1 passes wait and arrives at barrier (closes gen @3, barrier=5).
    - Cycle 4: Phase 5 schedules release for 4 + 2 = 6. W0 barrier=6, W1 barrier=7.
    - Cycle 5: W0 barrier=8, W1 barrier=9.
    - Cycle 6: Phase 5 releases W0 & W1; both issue fast and finish (issued=5).
    - Cycle 7: CTA retires -> cycles=7.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=4,
        barrier_release_cycles=2,
        units={
            "fast": {"scope": "partition", "count": 1, "interval": 1, "latency": 1},
            "slow": {"scope": "partition", "count": 1, "interval": 1, "latency": 3},
        },
    )
    plan = make_plan(
        labels={"case": "barrier_subset_and_release"},
        templates={
            "T": make_template(
                threads=96,
                roles=[
                    make_role(1, [op_barrier(0, 2), op_issue("fast")]),
                    make_role(1, [op_issue("slow", token="ts"), op_wait(["ts"]), op_barrier(0, 2), op_issue("fast")]),
                    make_role(1, [op_issue("fast", n=2)]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=7,
        grids=[{"start": 0, "end": 7}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=5, dependency=2, barrier=9)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("barrier_subset_and_release", plan, profile, expected)


def fixture_barrier_multi_generation() -> FixtureCase:
    """Two generations on the same barrier ID across consecutive/same cycles with release delay=0.

    Hand derivation (sms=1, partitions_per_sm=4, barrier_release_cycles=0, u0: lat=2):
    - Warps 0,1,2: [barrier(0, 2), issue u0]
    - Warp 3: [issue u0 -> t, wait([t]), barrier(0, 2), issue u0]
    Trace:
    - Cycle 0: W0 & W1 arrive (close gen 1 @0, barrier=2); W2 arrives (starts gen 2 open=1, barrier=3);
      W3 issues u0 (issued=1, t@2), stops at wait([t]).
    - Cycle 1: Phase 5 releases gen 1 (W0, W1 eligible @1+0=1); W0 & W1 issue u0 and finish (issued=3).
      W2 still waiting in gen 2 (barrier=4). W3 dependency=1.
    - Cycle 2: t visible! W2 barrier=5. W3 passes wait and arrives at barrier 0 (closes gen 2 @2, barrier=6).
    - Cycle 3: Phase 5 releases gen 2 (W2, W3 eligible @3+0=3); W2 & W3 issue u0 and finish (issued=5).
    - Cycle 4: CTA retires -> cycles=4.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=4,
        barrier_release_cycles=0,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 2}},
    )
    plan = make_plan(
        labels={"case": "barrier_multi_generation"},
        templates={
            "T": make_template(
                threads=128,
                roles=[
                    make_role(3, [op_barrier(0, 2), op_issue("u0")]),
                    make_role(1, [op_issue("u0", token="t"), op_wait(["t"]), op_barrier(0, 2), op_issue("u0")]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=4,
        grids=[{"start": 0, "end": 4}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=5, dependency=1, barrier=6)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("barrier_multi_generation", plan, profile, expected)


def fixture_barrier_in_loop() -> FixtureCase:
    """Barrier inside a loop with per-iteration token wait and barrier_release_cycles=1.

    Hand derivation (sms=1, partitions_per_sm=2, barrier_release_cycles=1, u0: interval=1 latency=2):
    - Role 0 (warp 0, part 0): loop(2, [issue(u0) -> t, wait([t]), barrier(0, 2)])
    - Role 1 (warp 1, part 1): loop(2, [barrier(0, 2), issue(u0)])
    Trace:
    - Cycle 0: W0 issues u0 (issued=1, t@2), stops at wait([t]). W1 arrives at barrier 0 (open=1, barrier=1).
    - Cycle 1: W0 dependency=1. W1 barrier=2.
    - Cycle 2: t visible; W0 passes wait and arrives at barrier 0 (closes gen 1 @2, barrier=3); W1 barrier=4.
    - Cycle 3: Phase 5 schedules release for 3+1=4; W0 barrier=5, W1 barrier=6.
    - Cycle 4: Phase 5 releases gen 1. W0 starts iter 1 (resets t), issues u0 (issued=2, t@6), stops at wait.
      W1 issues u0 (issued=3), post-grant starts iter 1 and arrives at barrier 0 (open=1; counts issued for cycle 4).
    - Cycle 5: W0 dependency=2. W1 barrier=7.
    - Cycle 6: t visible; W0 passes wait and arrives at barrier 0 (closes gen 2 @6, barrier=8); W1 barrier=9.
    - Cycle 7: Phase 5 schedules release for 7+1=8; W0 barrier=10, W1 barrier=11.
    - Cycle 8: Phase 5 releases gen 2. W0 exits loop and finishes (records nothing). W1 issues u0 (issued=4), finishes.
    - Cycle 9: CTA retires -> cycles=9.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        barrier_release_cycles=1,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 2}},
    )
    plan = make_plan(
        labels={"case": "barrier_in_loop"},
        templates={
            "T": make_template(
                threads=64,
                roles=[
                    make_role(1, [op_loop(2, [op_issue("u0", token="t"), op_wait(["t"]), op_barrier(0, 2)])]),
                    make_role(1, [op_loop(2, [op_barrier(0, 2), op_issue("u0")])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=9,
        grids=[{"start": 0, "end": 9}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=2, barrier=11)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("barrier_in_loop", plan, profile, expected)


def fixture_loop_per_iteration_tokens() -> FixtureCase:
    """Loop with per-iteration tokens, outer token capture, and sibling loop token name reuse.

    Hand derivation (sms=1, partitions_per_sm=1, u0: count=1 interval=1 latency=3):
    Program: [issue u0 -> outer, loop(2, [issue u0(after=[outer]) -> t, wait([t])]), loop(1, [issue u0(after=[outer]) -> t])]
    - Cycle 0: issues outer (visible@3) -> issued=1; post-grant enters loop 1 iter 0, stops at issue.
    - Cycles 1..2: dependency=2 (waiting on outer).
    - Cycle 3: outer visible! loop 1 iter 0 issues t (visible@6) -> issued=2; stops at wait([t]).
    - Cycles 4..5: dependency=4.
    - Cycle 6: t visible! passes wait, starts iter 1 (resets t!), issues t (visible@9) -> issued=3; stops at wait([t]).
    - Cycles 7..8: dependency=6.
    - Cycle 9: t visible! passes wait, exits loop 1, enters loop 2 iter 0, issues t (visible@12) -> issued=4; finishes!
    - Cycles 10..11: warp finished, waiting for t@12 before retirement.
    - Cycle 12: t visible -> CTA retires -> cycles=12.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 3}},
    )
    plan = make_plan(
        labels={"case": "loop_per_iteration_tokens"},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_issue("u0", token="outer"),
                            op_loop(2, [op_issue("u0", after=["outer"], token="t"), op_wait(["t"])]),
                            op_loop(1, [op_issue("u0", after=["outer"], token="t")]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=12,
        grids=[{"start": 0, "end": 12}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=6)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("loop_per_iteration_tokens", plan, profile, expected)


def fixture_loop_stale_completion() -> FixtureCase:
    """Stale completion from loop iteration 0 must not retire CTA before iteration 1's token is visible.

    Hand derivation (sms=1, partitions_per_sm=1, u0: count=1 interval=1 latency=5):
    Program: [loop(2, [issue u0 -> t])]
    - Cycle 0: iter 0 issues t (gen 1 visible@5) -> issued=1; post-grant enters iter 1, resets t (gen 2).
    - Cycle 1: iter 1 issues t (gen 2 visible@6) -> issued=2; post-grant exits loop, finishes.
    - Cycle 5: gen 1 completion arrives, ignored because gen 2 is active!
    - Cycle 6: gen 2 completion arrives -> Phase 2 retires CTA -> cycles=6.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 5}},
    )
    plan = make_plan(
        labels={"case": "loop_stale_completion"},
        templates={"T": make_template(roles=[make_role(1, [op_loop(2, [op_issue("u0", token="t")])])])},
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=6,
        grids=[{"start": 0, "end": 6}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return FixtureCase("loop_stale_completion", plan, profile, expected)


def fixture_arbitration_pair() -> list[FixtureCase]:
    """Difference between oldest and round_robin arbitration on one partition.

    Hand derivation (sms=1, partitions_per_sm=1, issue_per_partition=1,
    fast: interval=1 latency=1, slow: interval=1 latency=10):
    Template: 64 threads (2 warps on partition 0):
    - Warp 0: [issue fast n=3]
    - Warp 1: [issue slow -> ts, wait([ts])]
    Under oldest:
    - Cycles 0, 1, 2: Warp 0 wins all 3 slots, finishes at 2 (issued=3); Warp 1 gets issue_slot=3.
    - Cycle 3: Warp 1 issues slow (ts@13) -> issued=4.
    - Cycles 4..12: Warp 1 waits on ts -> dependency=9.
    - Cycle 13: ts visible -> Warp 1 finishes.
    - Cycle 14: CTA retires -> cycles=14.
    Under round_robin:
    - Cycle 0: Warp 0 issues fast g1 (last=(0,0)), Warp 1 issue_slot=1.
    - Cycle 1: Warp 1 issues slow (last=(0,1), ts@11), Warp 0 issue_slot=2.
    - Cycle 2: Warp 0 issues fast g2 (last=(0,0)), Warp 1 dependency=1.
    - Cycle 3: Warp 0 issues fast g3, finishes; Warp 1 dependency=2.
    - Cycles 4..10: Warp 1 dependency=9 total.
    - Cycle 11: ts visible -> Warp 1 finishes.
    - Cycle 12: CTA retires -> cycles=12.
    """
    units = {
        "fast": {"scope": "partition", "count": 1, "interval": 1, "latency": 1},
        "slow": {"scope": "partition", "count": 1, "interval": 1, "latency": 10},
    }
    plan = make_plan(
        labels={"case": "arbitration_pair"},
        templates={
            "T": make_template(
                threads=64,
                roles=[
                    make_role(1, [op_issue("fast", n=3)]),
                    make_role(1, [op_issue("slow", token="ts"), op_wait(["ts"])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    prof_oldest = make_profile(sms=1, partitions_per_sm=1, arbitration="oldest", units=units)
    exp_oldest = _output(
        cycles=14,
        grids=[{"start": 0, "end": 14}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=9, issue_slot=3)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    prof_rr = make_profile(sms=1, partitions_per_sm=1, arbitration="round_robin", units=units)
    exp_rr = _output(
        cycles=12,
        grids=[{"start": 0, "end": 12}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=9, issue_slot=2)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return [
        FixtureCase("arbitration_oldest", plan, prof_oldest, exp_oldest),
        FixtureCase("arbitration_round_robin", plan, prof_rr, exp_rr),
    ]


def fixture_cross_stream_and_same_stream() -> FixtureCase:
    """Cross-stream `after` dependencies combined with implicit same-stream ordering.

    Hand derivation (sms=2, max_blocks_per_sm=2, grid_launch_cycles=1):
    - T1: [issue u0 n=2], T2: [issue u0 n=4]
    - g0 (stream 0, T1): launchable@0, ready@1 -> start=1, issues 1..2, end=3 (SM 0).
    - g1 (stream 0, T2, waits stream pred g0) & g2 (stream 1, T1, after=[g0]):
      both launchable@3, ready@4.
      - g1 admits SM 1 (start=4), issues 4..7, end=8.
      - g2 admits SM 0 (start=4), issues 4..5, end=6.
    - g3 (stream 1, T1, waits stream pred g2): launchable@6, ready@7 -> admits SM 1 (start=7), issues 7..8, end=9.
    - g4 (stream 0, T1, waits stream pred g1 AND after=[g2]): launchable@8, ready@9 -> admits SM 0 (start=9), issues 9..10, end=11.
    """
    profile = make_profile(sms=2, max_blocks_per_sm=2, grid_launch_cycles=1)
    plan = make_plan(
        labels={"case": "cross_stream_and_same_stream"},
        templates={
            "T1": make_template(roles=[make_role(1, [op_issue("u0", n=2)])]),
            "T2": make_template(roles=[make_role(1, [op_issue("u0", n=4)])]),
        },
        grids=[
            make_grid("g0", "T1", stream=0),
            make_grid("g1", "T2", stream=0),
            make_grid("g2", "T1", stream=1, after=["g0"]),
            make_grid("g3", "T1", stream=1),
            make_grid("g4", "T1", stream=0, after=["g2"]),
        ],
    )
    expected = _output(
        cycles=11,
        grids=[
            {"start": 1, "end": 3},
            {"start": 4, "end": 8},
            {"start": 4, "end": 6},
            {"start": 7, "end": 9},
            {"start": 9, "end": 11},
        ],
        templates=[
            {"occupancy": 2, "limit": "blocks", "stalls": _stalls(issued=8)},
            {"occupancy": 2, "limit": "blocks", "stalls": _stalls(issued=4)},
        ],
        ctas_per_sm=[3, 2],
        peak_resident_ctas=2,
    )
    return FixtureCase("cross_stream_and_same_stream", plan, profile, expected)


def fixture_cta_dispatch_q16() -> FixtureCase:
    """Device cta_dispatch_q16=32768 (2 CTAs/cycle) throttles admission across 4 SMs.

    Hand derivation (sms=4, max_blocks_per_sm=2, cta_dispatch_q16=32768, program=[issue u0 n=3], ctas=5):
    - Cycle 0: CTAs 0, 1 admit SM 0, SM 1; issue g1.
    - Cycle 1: CTAs 2, 3 admit SM 2, SM 3 (resident=4); 0,1 issue g2; 2,3 issue g1.
    - Cycle 2: CTA 4 admits SM 0 (resident=5 = peak!); 0,1 finish; 2,3 issue g2; 4 issues g1.
    - Cycle 3: CTAs 0, 1 retire (resident=3); 2,3 finish; 4 issues g2.
    - Cycle 4: CTAs 2, 3 retire (resident=1); 4 finishes.
    - Cycle 5: CTA 4 retires -> cycles=5.
    """
    profile = make_profile(sms=4, max_blocks_per_sm=2, cta_dispatch_q16=32768)
    plan = make_plan(
        labels={"case": "cta_dispatch_q16"},
        templates={"T": make_template(roles=[make_role(1, [op_issue("u0", n=3)])])},
        grids=[make_grid("g0", "T", ctas=5)],
    )
    expected = _output(
        cycles=5,
        grids=[{"start": 0, "end": 5}],
        templates=[{"occupancy": 2, "limit": "blocks", "stalls": _stalls(issued=15)}],
        ctas_per_sm=[2, 1, 1, 1],
        peak_resident_ctas=5,
    )
    return FixtureCase("cta_dispatch_q16", plan, profile, expected)


def fixture_grid_and_cta_launch_cycles() -> FixtureCase:
    """Both grid_launch_cycles=3 and cta_launch_cycles=2 across two sequential grids.

    Hand derivation (sms=1, grid_launch_cycles=3, cta_launch_cycles=2, 2 warps, [issue u0 n=1]):
    - g0: launchable@0 -> ready@3 -> start=3. Launch cycles 3, 4 (launch=2*2=4).
      Eligible@5: both warps issue (issued=2). Retire@6 (g0.end=6).
    - g1: launchable@6 -> ready@9 -> start=9. Launch cycles 9, 10 (launch=8 total).
      Eligible@11: both warps issue (issued=4). Retire@12 (g1.end=12).
    """
    profile = make_profile(sms=1, grid_launch_cycles=3, cta_launch_cycles=2)
    plan = make_plan(
        labels={"case": "grid_and_cta_launch_cycles"},
        templates={"T": make_template(threads=64, roles=[make_role(2, [op_issue("u0", n=1)])])},
        grids=[
            make_grid("g0", "T", stream=0),
            make_grid("g1", "T", stream=0),
        ],
    )
    expected = _output(
        cycles=12,
        grids=[{"start": 3, "end": 6}, {"start": 9, "end": 12}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(launch=8, issued=4)}],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
    )
    return FixtureCase("grid_and_cta_launch_cycles", plan, profile, expected)


def fixture_empty_program_role() -> FixtureCase:
    """Empty program role finishes in its eligibility cycle with zero active stalls.

    Hand derivation (sms=1, cta_launch_cycles=2):
    - T_mixed (64 threads): Role 0 (1 warp, program=[]), Role 1 (1 warp, [issue u0 n=2]).
      - Cycles 0, 1: both warps in launch (launch=4).
      - Cycle 2: Role 0 finishes in eligibility cycle (records nothing); Role 1 issues g1 (issued=1).
      - Cycle 3: Role 1 issues g2, finishes (issued=2).
      - Cycle 4: CTA retires -> g0.end=4.
    - T_empty (32 threads): Role 0 (1 warp, program=[]).
      - Cycles 4, 5: launch=2.
      - Cycle 6: eligible, finishes immediately.
      - Cycle 7: CTA retires -> g1.end=7.
    """
    profile = make_profile(sms=1, cta_launch_cycles=2)
    plan = make_plan(
        labels={"case": "empty_program_role"},
        templates={
            "T_mixed": make_template(
                threads=64,
                roles=[make_role(1, []), make_role(1, [op_issue("u0", n=2)])],
            ),
            "T_empty": make_template(threads=32, roles=[make_role(1, [])]),
        },
        grids=[
            make_grid("g0", "T_mixed", stream=0),
            make_grid("g1", "T_empty", stream=0),
        ],
    )
    expected = _output(
        cycles=7,
        grids=[{"start": 0, "end": 4}, {"start": 4, "end": 7}],
        templates=[
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(launch=4, issued=2)},
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(launch=2)},
        ],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
    )
    return FixtureCase("empty_program_role", plan, profile, expected)


def fixture_deadlock_barrier_mismatch() -> FixtureCase:
    """Legal plan that deadlocks: Role A (2 warps) waits for 3 warps at barrier 0, Role B (1 warp) never arrives.

    Validated by plan validator (Role B does not declare barrier 0, so warps=3 is consistent and <= cta_warps=3).
    At cycle 0, Role A warps block on barrier 0; Role B finishes after issuing u0 (free@1).
    At cycle 1, u0 frees and no future events remain while Role A warps are stuck -> deadlock at cycle 1.
    """
    profile = make_profile(sms=1, partitions_per_sm=4)
    plan = make_plan(
        labels={"case": "deadlock_barrier_mismatch"},
        templates={
            "T": make_template(
                threads=96,
                roles=[
                    make_role(2, [op_barrier(0, 3)]),
                    make_role(1, [op_issue("u0", n=1)]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    return FixtureCase(
        "deadlock_barrier_mismatch",
        plan,
        profile,
        expected=None,
        expected_error="deadlock at cycle 1:",
    )


def fixture_deadlock_throttled_dispatch_1grid() -> FixtureCase:
    """Throttled dispatch deadlock (1 grid, 2 CTAs): un-admittable CTA 1 must report deadlock at cycle 0.

    Profile: sms=1, max_blocks_per_sm=1, cta_dispatch_q16=65536, launch delays 0.
    Template: 64 threads, Role 0 [barrier(0, 2)], Role 1 [].
    Cycle 0: CTA 0 admits on SM 0 (blocks_used=1), Role 0 blocks at barrier 0, Role 1 finishes.
    CTA 1 cannot admit because SM 0 is full; no future events remain -> deadlock at cycle 0.
    """
    profile = make_profile(
        sms=1,
        max_blocks_per_sm=1,
        cta_dispatch_q16=65536,
        grid_launch_cycles=0,
        cta_launch_cycles=0,
    )
    plan = make_plan(
        labels={"case": "deadlock_throttled_dispatch_1grid"},
        templates={
            "T": make_template(
                threads=64,
                roles=[make_role(1, [op_barrier(0, 2)]), make_role(1, [])],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    return FixtureCase(
        "deadlock_throttled_dispatch_1grid",
        plan,
        profile,
        expected=None,
        expected_error="deadlock at cycle 0:",
    )


def fixture_deadlock_throttled_dispatch_2grids() -> FixtureCase:
    """Throttled dispatch deadlock (2 grids on 2 streams): blocked second grid reports deadlock at cycle 0."""
    profile = make_profile(
        sms=1,
        max_blocks_per_sm=1,
        cta_dispatch_q16=65536,
        grid_launch_cycles=0,
        cta_launch_cycles=0,
    )
    plan = make_plan(
        labels={"case": "deadlock_throttled_dispatch_2grids"},
        templates={
            "T": make_template(
                threads=64,
                roles=[make_role(1, [op_barrier(0, 2)]), make_role(1, [])],
            )
        },
        grids=[
            make_grid("g0", "T", stream=0, ctas=1),
            make_grid("g1", "T", stream=1, ctas=1),
        ],
    )
    return FixtureCase(
        "deadlock_throttled_dispatch_2grids",
        plan,
        profile,
        expected=None,
        expected_error="deadlock at cycle 0:",
    )


def fixture_per_partition_regs_pair() -> list[FixtureCase]:
    """Distinguish per-partition register allocation from an SM-wide register pool.

    Profile: sms=1, partitions_per_sm=4, regs_per_sm=65536 (16384/partition), reg_alloc_unit=256,
    max_regs_per_thread=256, max_blocks_per_sm=32, max_warps_per_sm=48, cta_dispatch_q16=2048.
    - Case A (threads=96, regs_per_thread=96): 3 warps, reg_per_warp=3072.
      - SM-wide pool: floor(65536 / 9216) = 7 CTAs (7 CTAs would finish in 1 wave).
      - Per-partition: floor(4 * floor(16384 / 3072) / 3) = 20 // 3 = 6 CTAs!
      - With ctas=7: wave 1 admits 6 CTAs (cycle 0, issued=18, retires cycle 1);
        wave 2 admits 1 CTA (cycle 2, issued=21, retires cycle 3). peak_resident_ctas=6.
    - Case B (threads=32, regs_per_thread=112): 1 warp, reg_per_warp=3584.
      - SM-wide pool: floor(65536 / 3584) = 18 CTAs.
      - Per-partition: floor(4 * floor(16384 / 3584) / 1) = 16 CTAs!
      - With ctas=17: wave 1 admits 16 CTAs (cycle 0, issued=16, retires cycle 1);
        wave 2 admits 1 CTA (cycle 2, issued=17, retires cycle 3). peak_resident_ctas=16.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=4,
        max_blocks_per_sm=32,
        max_warps_per_sm=48,
        regs_per_sm=65536,
        max_regs_per_thread=256,
        reg_alloc_unit=256,
        cta_dispatch_q16=2048,
        issue_per_partition=8,
        units={"u0": {"scope": "partition", "count": 8, "interval": 1, "latency": 1}},
    )
    plan_96 = make_plan(
        labels={"case": "per_partition_regs_t96_r96"},
        templates={
            "T": make_template(
                threads=96,
                regs_per_thread=96,
                roles=[make_role(3, [op_issue("u0", n=1)])],
            )
        },
        grids=[make_grid("g0", "T", ctas=7)],
    )
    exp_96 = _output(
        cycles=3,
        grids=[{"start": 0, "end": 3}],
        templates=[{"occupancy": 6, "limit": "regs", "stalls": _stalls(issued=21)}],
        ctas_per_sm=[7],
        peak_resident_ctas=6,
    )
    plan_112 = make_plan(
        labels={"case": "per_partition_regs_t32_r112"},
        templates={
            "T": make_template(
                threads=32,
                regs_per_thread=112,
                roles=[make_role(1, [op_issue("u0", n=1)])],
            )
        },
        grids=[make_grid("g0", "T", ctas=17)],
    )
    exp_112 = _output(
        cycles=3,
        grids=[{"start": 0, "end": 3}],
        templates=[{"occupancy": 16, "limit": "regs", "stalls": _stalls(issued=17)}],
        ctas_per_sm=[17],
        peak_resident_ctas=16,
    )
    return [
        FixtureCase("per_partition_regs_t96_r96", plan_96, profile, exp_96),
        FixtureCase("per_partition_regs_t32_r112", plan_112, profile, exp_112),
    ]


def fixture_mixed_template_partition_placement() -> FixtureCase:
    """Mixed templates where greedy most-free-register placement changes partition contention and cycles.

    Hand derivation (sms=1, partitions_per_sm=2, regs_per_sm=2048 -> 1024/part, reg_alloc_unit=256,
    max_blocks_per_sm=4, max_warps_per_sm=8, issue_per_partition=1, u0: count=2 interval=1 latency=1):
    - T_heavy: 1w, regs_per_thread=24 (768 regs/warp), occ=2 ("regs"), [issue u0 n=3].
    - T_light: 1w, regs_per_thread=8 (256 regs/warp), occ=4 ("blocks"), [issue u0 n=2].
    - Cycle 0 Phase 4:
      - g0 (T_heavy, 768) -> Partition 0 (free=[256, 1024]).
      - g1 (T_light, 256) -> Partition 1 (1024 > 256; free=[256, 768]).
      - g2 (T_light, 256) -> Partition 1 (768 > 256; free=[256, 512]).
      (Contrast: modulo placement would put g2 on Partition 0 with g0, causing 5 total cycles.)
    - Cycle 0: g0 issues on P0 (heavy.issued=1); g1 wins P1 (light.issued=1), g2 loses P1 (light.issue_slot=1).
    - Cycle 1: g0 issues on P0 (heavy.issued=2); g1 issues & finishes on P1 (light.issued=2), g2 loses P1 (light.issue_slot=2).
    - Cycle 2: g1 retires (g1.end=2). g0 issues & finishes on P0 (heavy.issued=3); g2 issues g1 on P1 (light.issued=3).
    - Cycle 3: g0 retires (g0.end=3). g2 issues g2 & finishes on P1 (light.issued=4).
    - Cycle 4: g2 retires (g2.end=4).
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        max_blocks_per_sm=4,
        max_warps_per_sm=8,
        regs_per_sm=2048,
        reg_alloc_unit=256,
        issue_per_partition=1,
        units={"u0": {"scope": "partition", "count": 2, "interval": 1, "latency": 1}},
    )
    plan = make_plan(
        labels={"case": "mixed_template_partition_placement"},
        templates={
            "T_heavy": make_template(threads=32, regs_per_thread=24, roles=[make_role(1, [op_issue("u0", n=3)])]),
            "T_light": make_template(threads=32, regs_per_thread=8, roles=[make_role(1, [op_issue("u0", n=2)])]),
        },
        grids=[
            make_grid("g0", "T_heavy", stream=0),
            make_grid("g1", "T_light", stream=1),
            make_grid("g2", "T_light", stream=2),
        ],
    )
    expected = _output(
        cycles=4,
        grids=[{"start": 0, "end": 3}, {"start": 0, "end": 2}, {"start": 0, "end": 4}],
        templates=[
            {"occupancy": 2, "limit": "regs", "stalls": _stalls(issued=3)},
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, issue_slot=2)},
        ],
        ctas_per_sm=[3],
        peak_resident_ctas=3,
    )
    return FixtureCase("mixed_template_partition_placement", plan, profile, expected)


def fixture_mem_cold_load_miss() -> FixtureCase:
    """Single cold load miss with 2:1 core:L2 clock ratio and fractional q16 latency."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        core_mhz=2000,
        l2_mhz=1000,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=1,
        l2_merge_limit=1,
        l2_lookup_queue=2,
        dram_channels=1,
        rop_cycles=3,
        return_cycles=2,
        dram_latency_q16=5 * 65536 + 1,
        dram_service_q16=1 * 65536,
    )
    plan = make_plan(
        labels={"case": "mem_cold_load_miss"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_load(bytes=4, lanes=1, token="t0"), op_wait(["t0"])])]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=23,
        grids=[{"start": 0, "end": 23}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=21)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=4, load_sectors=1, l2_misses=1, dram_read_sectors=1),
    )
    return FixtureCase("mem_cold_load_miss", plan, profile, expected)


def fixture_mem_hit_after_miss() -> FixtureCase:
    """Second dependent load to a different offset in the same sector hits L2."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=1,
        l2_merge_limit=1,
        l2_lookup_queue=4,
        rop_cycles=1,
        return_cycles=1,
        dram_latency_q16=10 * 65536,
        dram_service_q16=2 * 65536,
    )
    plan = make_plan(
        labels={"case": "mem_hit_after_miss"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(bytes=4, lanes=1, address=make_address(offset=0), token="t0"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=16), after=["t0"], token="t1"),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=23,
        grids=[{"start": 0, "end": 23}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=20)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_hits=1, l2_misses=1, dram_read_sectors=1),
    )
    return FixtureCase("mem_hit_after_miss", plan, profile, expected)


def fixture_mem_coalesce_and_repeat() -> FixtureCase:
    """8 lanes coalesced to 2 distinct sectors (ascending) plus a descending repeat re-requesting both."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=2,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=1,
        return_cycles=1,
        dram_latency_q16=10 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_coalesce_and_repeat"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(bytes=8, lanes=8, address=make_address(offset=0, lane=8), token="t0"),
                            op_load(bytes=8, lanes=8, address=make_address(offset=56, lane=-8), after=["t0"], token="t1"),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=26,
        grids=[{"start": 0, "end": 26}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=23)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=128, load_sectors=4, l2_hits=2, l2_misses=2, dram_read_sectors=2),
    )
    return FixtureCase("mem_coalesce_and_repeat", plan, profile, expected)


def fixture_mem_partial_final_warp_lanes() -> FixtureCase:
    """Partial final warp (35 threads): warp 0 uses 4 active lanes, warp 1 uses 3 active lanes."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=2,
        l2_mshrs=8,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=1 * 65536,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_partial_final_warp_lanes"},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template(
                threads=35,
                roles=[
                    make_role(
                        2,
                        [
                            op_load(bytes=16, lanes=4, address=make_address(offset=0, warp=256, lane=32), token="t0"),
                            op_wait(["t0"]),
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=16,
        grids=[{"start": 0, "end": 16}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=25)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=112, load_sectors=7, l2_misses=7, dram_read_sectors=7),
    )
    return FixtureCase("mem_partial_final_warp_lanes", plan, profile, expected)


def fixture_mem_lookup_queue_retry() -> FixtureCase:
    """Lookup queue depth=1 with 2:1 clock ratio forces exact retry cycle k->first (> c+1)."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        core_mhz=2000,
        l2_mhz=1000,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=1,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=0,
        dram_service_q16=0,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_lookup_queue_retry"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_store(bytes=16, lanes=6, address=make_address(lane=16), token="s0"), op_wait(["s0"])])]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=9,
        grids=[{"start": 0, "end": 9}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=7)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=96, store_sectors=3, l2_misses=3, retries=2),
    )
    return FixtureCase("mem_lookup_queue_retry", plan, profile, expected)


def fixture_mem_mshr_exhaustion_retry() -> FixtureCase:
    """MSHR exhaustion (l2_mshrs=1) rejects 2nd miss until MSHR 0 release tick."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=1,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=8 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_mshr_exhaustion_retry"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_load(bytes=4, lanes=2, address=make_address(lane=128), token="t0"), op_wait(["t0"])])]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=23,
        grids=[{"start": 0, "end": 23}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=21)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, retries=1, dram_read_sectors=2),
    )
    return FixtureCase("mem_mshr_exhaustion_retry", plan, profile, expected)


def fixture_mem_merge_limit_retry() -> FixtureCase:
    """l2_merge_limit=2 accepts 1 miss + 1 merge, rejects 3rd reader at cycle 1, retries as hit at cycle 9."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=2,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=8 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_merge_limit_retry"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                threads=96,
                roles=[make_role(3, [op_load(bytes=4, lanes=1, token="t0"), op_wait(["t0"])])],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=14,
        grids=[{"start": 0, "end": 14}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=3, dependency=32, unit_busy=1)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_hits=1, l2_merges=1, l2_misses=1, retries=1, dram_read_sectors=1),
    )
    return FixtureCase("mem_merge_limit_retry", plan, profile, expected)


def fixture_mem_dirty_eviction_writeback() -> FixtureCase:
    """Dirty 2-sector line eviction writes back 2 DRAM sectors; subsequent clean eviction skips transfer."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_dirty_eviction_writeback"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=16, lanes=4, address=make_address(offset=0, lane=16), token="s0"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=128), after=["s0"], token="t1"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=256), after=["t1"], token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=28,
        grids=[{"start": 0, "end": 28}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=24)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(
            useful_bytes=72,
            load_sectors=2,
            store_sectors=2,
            l2_misses=4,
            dram_read_sectors=2,
            dram_write_sectors=2,
        ),
    )
    return FixtureCase("mem_dirty_eviction_writeback", plan, profile, expected)


def fixture_mem_port_capacity_stall() -> FixtureCase:
    """Warp 0 fills sm_queue_sectors=32; Warp 1 incurs memory_queue stall on cycle 0."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=4,
        l2_sets=4,
        l2_ways=2,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=0,
        dram_service_q16=0,
        sm_sector_q16=65536,
        sm_queue_sectors=32,
    )
    plan = make_plan(
        labels={"case": "mem_port_capacity_stall"},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template(
                threads=64,
                roles=[
                    make_role(1, [op_load(bytes=4, lanes=32, address=make_address(lane=32), token="t0"), op_wait(["t0"])]),
                    make_role(1, [op_load(bytes=4, lanes=1, address=make_address(), token="t1"), op_wait(["t1"])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=36,
        grids=[{"start": 0, "end": 36}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=66, memory_queue=1)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=132, load_sectors=33, l2_hits=1, l2_misses=32, dram_read_sectors=32),
    )
    return FixtureCase("mem_port_capacity_stall", plan, profile, expected)


def fixture_mem_sm_sector_q16() -> FixtureCase:
    """sm_sector_q16=65536 throttles 4-sector load submission across cycles 0..3."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=2 * 65536,
        dram_service_q16=0,
        sm_sector_q16=65536,
        sm_queue_sectors=32,
    )
    plan = make_plan(
        labels={"case": "mem_sm_sector_q16"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_load(bytes=4, lanes=4, address=make_address(lane=32), token="t0"), op_wait(["t0"])])]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=10,
        grids=[{"start": 0, "end": 10}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=8)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=16, load_sectors=4, l2_misses=4, dram_read_sectors=4),
    )
    return FixtureCase("mem_sm_sector_q16", plan, profile, expected)


def fixture_mem_two_sms_same_cycle_order() -> FixtureCase:
    """Two SMs contend on one L2 partition (l2_mshrs=1): SM 0 submits before SM 1."""
    profile = make_profile(
        sms=2,
        partitions_per_sm=1,
        cta_dispatch_q16=32768,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=1,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=5 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
    )
    plan = make_plan(
        labels={"case": "mem_two_sms_same_cycle_order"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_load(bytes=4, lanes=1, address=make_address(cta=128), token="t0"), op_wait(["t0"])])]
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    expected = _output(
        cycles=17,
        grids=[{"start": 0, "end": 17}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=23)}],
        ctas_per_sm=[1, 1],
        peak_resident_ctas=2,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, retries=1, dram_read_sectors=2),
    )
    return FixtureCase("mem_two_sms_same_cycle_order", plan, profile, expected)


def fixture_mem_implicit_token_gates_retirement() -> FixtureCase:
    """Untokenized store and load (token=None) still gate CTA retirement via implicit tokens."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=2,
        return_cycles=3,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_implicit_token_gates_retirement"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T_store": make_template(roles=[make_role(1, [op_store(bytes=16, lanes=2, address=make_address(lane=16), token=None)])]),
            "T_load": make_template(roles=[make_role(1, [op_load(bytes=4, lanes=1, address=make_address(offset=64), token=None)])]),
        },
        grids=[
            make_grid("g0", "T_store", stream=0),
            make_grid("g1", "T_load", stream=0),
        ],
    )
    expected = _output(
        cycles=26,
        grids=[{"start": 0, "end": 7}, {"start": 7, "end": 26}],
        templates=[
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1)},
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1)},
        ],
        ctas_per_sm=[2],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=36, load_sectors=1, store_sectors=1, l2_misses=2, dram_read_sectors=1),
    )
    return FixtureCase("mem_implicit_token_gates_retirement", plan, profile, expected)


def fixture_mem_loop_stale_completion() -> FixtureCase:
    """Out-of-order loop memory completion: iter 1 hits L2 early while iter 0 cold miss still gates retirement."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=4,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=15 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_loop_stale_completion"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=16, lanes=2, address=make_address(offset=128, lane=16), token="s0"),
                            op_wait(["s0"]),
                            op_loop(2, [op_load(bytes=4, lanes=1, address=make_address(offset=0, loop=[128]), token="t")]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=21,
        grids=[{"start": 0, "end": 21}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=1)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=40, load_sectors=2, store_sectors=1, l2_hits=1, l2_misses=2, dram_read_sectors=1),
    )
    return FixtureCase("mem_loop_stale_completion", plan, profile, expected)


def fixture_mem_xor7_vs_linear_pair() -> list[FixtureCase]:
    """Compare linear vs xor7 L2 hash on a high-address (1<<42) 4MiB-strided 1-way set conflict."""
    base = 1 << 42
    stride = 1 << 22
    plan = make_plan(
        labels={"case": "mem_xor7_vs_linear"},
        buffers={"buf": make_buffer(base, 2 * stride)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(bytes=4, lanes=1, address=make_address(offset=0), token="t0"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=stride), after=["t0"], token="t1"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=0), after=["t1"], token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    prof_linear = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=128,
        l2_sets=256,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        l2_hash="linear",
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    exp_linear = _output(
        cycles=43,
        grids=[{"start": 0, "end": 43}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=39)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_misses=3, dram_read_sectors=3),
    )
    prof_xor7 = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=128,
        l2_sets=256,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        l2_hash="xor7",
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    exp_xor7 = _output(
        cycles=31,
        grids=[{"start": 0, "end": 31}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=27)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_hits=1, l2_misses=2, dram_read_sectors=2),
    )
    return [
        FixtureCase("mem_hash_linear_conflict", plan, prof_linear, exp_linear),
        FixtureCase("mem_hash_xor7_spread", plan, prof_xor7, exp_xor7),
    ]


def fixture_mem_contiguous_vs_permuted_pair() -> list[FixtureCase]:
    """Equal useful_bytes (8B) across contiguous (warp=128) vs colliding (warp=512) address layouts."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=4,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=1,
        l2_merge_limit=1,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
    )
    plan_contig = make_plan(
        labels={"case": "mem_contiguous"},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template(
                threads=64,
                roles=[make_role(2, [op_load(bytes=4, lanes=1, address=make_address(warp=128), token="t0"), op_wait(["t0"])])],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    exp_contig = _output(
        cycles=19,
        grids=[{"start": 0, "end": 19}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=32)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    plan_perm = make_plan(
        labels={"case": "mem_permuted_collision"},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template(
                threads=64,
                roles=[make_role(2, [op_load(bytes=4, lanes=1, address=make_address(warp=512), token="t0"), op_wait(["t0"])])],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    exp_perm = _output(
        cycles=31,
        grids=[{"start": 0, "end": 31}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=44)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, retries=2, dram_read_sectors=2),
    )
    return [
        FixtureCase("mem_contiguous_no_conflict", plan_contig, profile, exp_contig),
        FixtureCase("mem_permuted_partition_conflict", plan_perm, profile, exp_perm),
    ]


def fixture_barrier_per_warp_scaling_triple() -> list[FixtureCase]:
    """Barrier release scales linearly with participating warps (w=1, 2, 32).

    Hand derivation (sms=1, partitions_per_sm=4, barrier_release_cycles=1, barrier_cycles_per_warp=2,
    u0: count=8 interval=1 latency=1, issue_per_partition=8):
    - Program: [barrier(0, w), issue("u0")] across w warps.
    - All w warps arrive at cycle t=0 (barrier += w).
    - Phase 5 of cycle 1 sets eligible = 1 + 1 + 2*w = 2 + 2*w.
    - Waiting barrier cycles: (1 + 2*w) * w + w = (2 + 2*w) * w?
      Check: cycle 0 (w), cycles 1 .. 1 + 2*w (count = 1 + 2*w cycles, each w warps) -> total barrier = (2 + 2*w) * w!
      - w=1: elig=4, barrier=(2+2)*1 = 4, issued=1 at cycle 4, retires cycle 5 -> cycles=5.
      - w=2: elig=6, barrier=(2+4)*2 = 12, issued=2 at cycle 6, retires cycle 7 -> cycles=7.
      - w=32: elig=66, barrier=(2+64)*32 = 2112, issued=32 at cycle 66, retires cycle 67 -> cycles=67.
    """
    cases: list[FixtureCase] = []
    for warps in (1, 2, 32):
        profile = make_profile(
            sms=1,
            partitions_per_sm=4,
            max_threads_per_block=1024,
            max_warps_per_sm=32,
            regs_per_sm=32768,
            issue_per_partition=8,
            barrier_release_cycles=1,
            barrier_cycles_per_warp=2,
            units={"u0": {"scope": "partition", "count": 8, "interval": 1, "latency": 1}},
        )
        plan = make_plan(
            labels={"case": f"barrier_per_warp_w{warps}"},
            templates={
                "T": make_template(
                    threads=warps * 32,
                    roles=[make_role(warps, [op_barrier(0, warps), op_issue("u0")])],
                )
            },
            grids=[make_grid("g0", "T")],
        )
        expected = _output(
            cycles=3 + 2 * warps,
            grids=[{"start": 0, "end": 3 + 2 * warps}],
            templates=[
                {
                    "occupancy": 4 if warps <= 8 else (32 // warps),
                    "limit": "blocks" if warps < 8 else "warps",
                    "stalls": _stalls(issued=warps, barrier=(2 + 2 * warps) * warps),
                }
            ],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
        )
        cases.append(FixtureCase(f"barrier_per_warp_w{warps}", plan, profile, expected))
    return cases


def fixture_graph_launch_delay_pair() -> list[FixtureCase]:
    """Graph launch delay (graph_launch_cycles=5) charged once before any grid can launch across two streams.

    Hand derivation (sms=2, max_blocks_per_sm=2, graph_launch_cycles=5, grid_launch_cycles=2, cta_launch_cycles=1):
    Grids: g0 (stream 0, [issue n=2]), g1 (stream 1, [issue n=2]), g2 (stream 0, after=[g1], [issue n=2]).
    - When interval={"graph_launch": True}:
      - g0, g1 launchable@5, ready@7 -> start=7, eligible@8, issue 8..9, end=10.
      - g2 launchable@10, ready@12 -> start=12, eligible@13, issue 13..14, end=15.
    - When interval={"graph_launch": False}:
      - g0, g1 launchable@0, ready@2 -> start=2, end=5; g2 launchable@5, ready@7 -> start=7, end=10.
    """
    profile = make_profile(
        sms=2,
        max_blocks_per_sm=2,
        graph_launch_cycles=5,
        grid_launch_cycles=2,
        cta_launch_cycles=1,
    )
    templates = {"T": make_template(roles=[make_role(1, [op_issue("u0", n=2)])])}
    grids = [
        make_grid("g0", "T", stream=0),
        make_grid("g1", "T", stream=1),
        make_grid("g2", "T", stream=0, after=["g1"]),
    ]
    plan_on = make_plan(labels={"case": "graph_launch_on"}, interval={"graph_launch": True}, templates=templates, grids=grids)
    exp_on = _output(
        cycles=15,
        grids=[{"start": 7, "end": 10}, {"start": 7, "end": 10}, {"start": 12, "end": 15}],
        templates=[{"occupancy": 2, "limit": "blocks", "stalls": _stalls(launch=3, issued=6)}],
        ctas_per_sm=[2, 1],
        peak_resident_ctas=2,
    )
    plan_off = make_plan(labels={"case": "graph_launch_off"}, interval={"graph_launch": False}, templates=templates, grids=grids)
    exp_off = _output(
        cycles=10,
        grids=[{"start": 2, "end": 5}, {"start": 2, "end": 5}, {"start": 7, "end": 10}],
        templates=[{"occupancy": 2, "limit": "blocks", "stalls": _stalls(launch=3, issued=6)}],
        ctas_per_sm=[2, 1],
        peak_resident_ctas=2,
    )
    return [
        FixtureCase("graph_launch_delay_true", plan_on, profile, exp_on),
        FixtureCase("graph_launch_delay_false", plan_off, profile, exp_off),
    ]


def fixture_mem_partial_store_unfilled_then_read_miss() -> FixtureCase:
    """Partial store to unfilled sector leaves fill=0 so subsequent read still misses and clears mask."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_partial_store_unfilled_then_read_miss"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=8, lanes=1, address=make_address(offset=0), token="s0"),
                            op_load(bytes=8, lanes=1, address=make_address(offset=8), after=["s0"], token="t1"),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=17,
        grids=[{"start": 0, "end": 17}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=14)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=16, load_sectors=1, store_sectors=1, l2_misses=2, dram_read_sectors=1),
    )
    return FixtureCase("mem_partial_store_unfilled_then_read_miss", plan, profile, expected)


def fixture_mem_two_partial_stores_union_full_then_read_hit() -> FixtureCase:
    """Two partial stores covering [0..16) and [16..32) fill the sector so a subsequent read hits."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_two_partial_stores_union_full_then_read_hit"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=16, lanes=1, address=make_address(offset=0), token="s0"),
                            op_store(bytes=16, lanes=1, address=make_address(offset=16), after=["s0"], token="s1"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=8), after=["s1"], token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=7,
        grids=[{"start": 0, "end": 7}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=3)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=36, load_sectors=1, store_sectors=2, l2_hits=1, l2_misses=2),
    )
    return FixtureCase("mem_two_partial_stores_union_full_then_read_hit", plan, profile, expected)


def fixture_mem_dirty_partial_sector_writeback() -> FixtureCase:
    """Multiple partial stores to 2 sectors in 1 line evict as 2 DRAM write-back sectors."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=2 * 65536,
    )
    plan = make_plan(
        labels={"case": "mem_dirty_partial_sector_writeback"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=4, lanes=1, address=make_address(offset=0), token="s0"),
                            op_store(bytes=4, lanes=1, address=make_address(offset=8), after=["s0"], token="s1"),
                            op_store(bytes=4, lanes=1, address=make_address(offset=32), after=["s1"], token="s2"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=128), after=["s2"], token="t3"),
                            op_wait(["t3"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=21,
        grids=[{"start": 0, "end": 21}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=16)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(
            useful_bytes=16,
            load_sectors=1,
            store_sectors=3,
            l2_misses=4,
            dram_read_sectors=1,
            dram_write_sectors=2,
        ),
    )
    return FixtureCase("mem_dirty_partial_sector_writeback", plan, profile, expected)


def fixture_mem_partial_store_from_partial_final_warp() -> FixtureCase:
    """Partial final warp (threads=35) writes a partial sector (24B) while warp 0 writes full (32B)."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        l2_merge_limit=2,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_partial_store_from_partial_final_warp"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template(
                threads=35,
                roles=[
                    make_role(
                        2,
                        [
                            op_store(bytes=8, lanes=4, address=make_address(offset=0, warp=32, lane=8), token="s0"),
                            op_load(bytes=8, lanes=1, address=make_address(offset=24, warp=32), after=["s0"], token="t1"),
                            op_wait(["t1"]),
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=12,
        grids=[{"start": 0, "end": 12}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=11)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(
            useful_bytes=72,
            load_sectors=2,
            store_sectors=2,
            l2_hits=1,
            l2_misses=3,
            dram_read_sectors=1,
        ),
    )
    return FixtureCase("mem_partial_store_from_partial_final_warp", plan, profile, expected)


def fixture_dispatch_q16_86000() -> FixtureCase:
    """Fractional cta_dispatch_q16=86000 (~1.312 cycles/CTA) admits CTAs at cycles 0, 1, 2, 3, 5 (skips 4).

    Hand derivation (sms=8, max_blocks_per_sm=1, cta_dispatch_q16=86000, [issue u0 n=2], ctas=5):
    - Cycle 0 (<65536): CTA 0 admits (SM 0, retires@2), next_q=86000.
    - Cycle 1 (<131072): CTA 1 admits (SM 1, retires@3), next_q=172000.
    - Cycle 2 (<196608): CTA 0 retires; CTA 2 admits (SM 2, retires@4), next_q=258000 (resident=2).
    - Cycle 3 (<262144): CTA 1 retires; CTA 3 admits (SM 3, retires@5), next_q=344000 (resident=2).
    - Cycle 4 (<327680): 344000 >= 327680 -> skipped! CTA 2 retires (resident=1).
    - Cycle 5 (<393216): CTA 3 retires; CTA 4 admits (SM 4, issues 5..6, retires@7), next_q=430000.
    - Cycle 7: CTA 4 retires -> cycles=7, peak_resident_ctas=2.
    """
    profile = make_profile(sms=8, max_blocks_per_sm=1, cta_dispatch_q16=86000)
    plan = make_plan(
        labels={"case": "dispatch_q16_86000"},
        templates={"T": make_template(roles=[make_role(1, [op_issue("u0", n=2)])])},
        grids=[make_grid("g0", "T", ctas=5)],
    )
    expected = _output(
        cycles=7,
        grids=[{"start": 0, "end": 7}],
        templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=10)}],
        ctas_per_sm=[1, 1, 1, 1, 1, 0, 0, 0],
        peak_resident_ctas=2,
    )
    return FixtureCase("dispatch_q16_86000", plan, profile, expected)


def fixture_dispatch_q16_32768_and_idle_gap() -> list[FixtureCase]:
    """cta_dispatch_q16=32768 admits 2 CTAs/cycle and resets next_q to max(next_q, now*65536) after idle gaps.

    Case 1 (dispatch_q16_32768): 5 CTAs on 6 SMs -> cycles 0, 0, 1, 1, 2 -> retires at 4, peak=4.
    Case 2 (dispatch_q16_no_burst_after_idle):
    - g0 (1 CTA, n=3) admits at 0 (next_q=32768), retires at 3.
    - g1 (stream=0, 3 CTAs, n=2) becomes launchable at 3: next_q updates max(32768, 3*65536)+32768,
      admitting 2 CTAs at cycle 3 and 1 at cycle 4 (NOT all 3 at cycle 3!), retiring at 6 -> cycles=6.
    """
    profile = make_profile(sms=6, max_blocks_per_sm=1, cta_dispatch_q16=32768)
    plan_5 = make_plan(
        labels={"case": "dispatch_q16_32768"},
        templates={"T": make_template(roles=[make_role(1, [op_issue("u0", n=2)])])},
        grids=[make_grid("g0", "T", ctas=5)],
    )
    exp_5 = _output(
        cycles=4,
        grids=[{"start": 0, "end": 4}],
        templates=[{"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=10)}],
        ctas_per_sm=[1, 1, 1, 1, 1, 0],
        peak_resident_ctas=4,
    )
    plan_gap = make_plan(
        labels={"case": "dispatch_q16_no_burst_after_idle"},
        templates={
            "T0": make_template(roles=[make_role(1, [op_issue("u0", n=3)])]),
            "T1": make_template(roles=[make_role(1, [op_issue("u0", n=2)])]),
        },
        grids=[make_grid("g0", "T0", stream=0, ctas=1), make_grid("g1", "T1", stream=0, ctas=3)],
    )
    exp_gap = _output(
        cycles=6,
        grids=[{"start": 0, "end": 3}, {"start": 3, "end": 6}],
        templates=[
            {"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=3)},
            {"occupancy": 1, "limit": "blocks", "stalls": _stalls(issued=6)},
        ],
        ctas_per_sm=[1, 1, 1, 1, 0, 0],
        peak_resident_ctas=3,
    )
    return [
        FixtureCase("dispatch_q16_32768", plan_5, profile, exp_5),
        FixtureCase("dispatch_q16_no_burst_after_idle", plan_gap, profile, exp_gap),
    ]


def fixture_mem_writeback_entries_retry() -> FixtureCase:
    """L2 writeback entry limit=4 rejects dirty eviction using kth-smallest completion tick.

    Hand derivation (1 partition, 1 set, 1 way, l2_writeback_entries=4, dram_latency_q16=10*65536, rop=0, ret=0):
    - Op 0: store 64B (2 sectors) -> tag=0 (2 dirty sectors), ready@3.
    - Op 1 (c=3): store 64B (2 sectors) -> tag=128 (2 dirty sectors), evicts tag=0 at t=4 (wb1=5+10=15 -> [15,15]), ready@6.
    - Op 2 (c=6): store 96B (3 sectors) -> tag=256 (3 dirty sectors), evicts tag=128 at t=7 (wb2=8+10=18 -> [15,15,18,18]), ready@10.
    - Op 3 (c=10): load 4B -> tag=384, needs evict tag=256 (d=3):
      t=11, busy=4, 4+3=7 > 4 -> rejects with (7-4)=3rd smallest of [15,15,18,18] = 18! retry_cycle = 17!
    - Retry at c=17: t=18, busy=0 -> evicts tag=256 (wb3=29), read miss 384 (f=29, d=30, ready=31).
    - Cycle 32: CTA retires -> cycles=32.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        l2_writeback_entries=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
        dram_banks=1,
        dram_row_bytes=256,
        dram_row_miss_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_writeback_entries_retry"},
        buffers={"buf": make_buffer(0, 1024)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_store(bytes=16, lanes=4, address=make_address(offset=0, lane=16), token="s0"),
                            op_store(bytes=16, lanes=4, address=make_address(offset=128, lane=16), after=["s0"], token="s1"),
                            op_store(bytes=16, lanes=6, address=make_address(offset=256, lane=16), after=["s1"], token="s2"),
                            op_load(bytes=4, lanes=1, address=make_address(offset=384), after=["s2"], token="t3"),
                            op_wait(["t3"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=32,
        grids=[{"start": 0, "end": 32}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=27)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(
            useful_bytes=228,
            load_sectors=1,
            store_sectors=7,
            l2_misses=8,
            retries=1,
            dram_read_sectors=1,
            dram_write_sectors=7,
        ),
    )
    return FixtureCase("mem_writeback_entries_retry", plan, profile, expected)


def fixture_mem_dram_row_hit_vs_miss_pair() -> list[FixtureCase]:
    """Same-row second miss (offset=128) saves dram_row_miss_q16=10 compared to different-row miss (offset=256)."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=1 * 65536,
        dram_banks=1,
        dram_row_bytes=256,
        dram_row_miss_q16=10 * 65536,
    )
    cases: list[FixtureCase] = []
    for name, second_off, exp_cycles, exp_dep in (
        ("mem_dram_row_hit", 128, 29, 26),
        ("mem_dram_row_miss", 256, 39, 36),
    ):
        plan = make_plan(
            labels={"case": name},
            buffers={"buf": make_buffer(0, 1024)},
            templates={
                "T": make_template(
                    roles=[
                        make_role(
                            1,
                            [
                                op_load(bytes=4, lanes=1, address=make_address(offset=0), token="t0"),
                                op_load(bytes=4, lanes=1, address=make_address(offset=second_off), after=["t0"], token="t1"),
                                op_wait(["t1"]),
                            ],
                        )
                    ]
                )
            },
            grids=[make_grid("g0", "T")],
        )
        expected = _output(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=exp_dep)}],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
            memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
        )
        cases.append(FixtureCase(name, plan, profile, expected))
    return cases


def fixture_mem_dram_bank_interleave_pair() -> list[FixtureCase]:
    """Bank interleaving (bank 0, bank 1, bank 0) preserves open row 0 on bank 0 (48 vs 58 cycles)."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1,
        l2_ways=1,
        l2_mshrs=2,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=1 * 65536,
        dram_banks=2,
        dram_row_bytes=256,
        dram_row_miss_q16=10 * 65536,
    )
    cases: list[FixtureCase] = []
    for name, mid_off, exp_cycles, exp_dep in (
        ("mem_dram_bank_interleave_hit", 256, 48, 44),
        ("mem_dram_bank_conflict_miss", 512, 58, 54),
    ):
        plan = make_plan(
            labels={"case": name},
            buffers={"buf": make_buffer(0, 2048)},
            templates={
                "T": make_template(
                    roles=[
                        make_role(
                            1,
                            [
                                op_load(bytes=4, lanes=1, address=make_address(offset=0), token="t0"),
                                op_load(bytes=4, lanes=1, address=make_address(offset=mid_off), after=["t0"], token="t1"),
                                op_load(bytes=4, lanes=1, address=make_address(offset=128), after=["t1"], token="t2"),
                                op_wait(["t2"]),
                            ],
                        )
                    ]
                )
            },
            grids=[make_grid("g0", "T")],
        )
        expected = _output(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=exp_dep)}],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
            memory=_memory(useful_bytes=12, load_sectors=3, l2_misses=3, dram_read_sectors=3),
        )
        cases.append(FixtureCase(name, plan, profile, expected))
    return cases


def fixture_mem_sm_line_q16_pair() -> list[FixtureCase]:
    """Fractional sm_sector_q16=20000 + sm_line_q16=90000: 4 sectors in 1 line (10 cycles) vs 4 lines (12 cycles).

    Derivation (core=l2=1000 MHz, rop=return=0, dram_latency=2, dram_service=0):
    - 1 line [0,32,64,96]: only sector 0 has new_line=True.
      c=0: S0 accepted, next_q = 20000 + 90000 = 110000 (>=65536). t=1, transfer=4, f=4, rel=5, ret=6.
      c=1 (limit 131072): S1 accepted (next_q=130000 < 131072), then S2 accepted (next_q=150000 >= 131072).
      c=2 (limit 196608): S3 accepted (next_q=170000). t=4, transfer=6, f=max(7,6)=7, rel=8, ready=9 -> ret=9.
      Wait stalls c=1..8 (8 cycles), finishes c=9, retires c=10.
    - 4 lines [0,128,256,384]: every sector has new_line=True (+110000 each).
      c=0: S0 accepted, next_q=110000, ret=6.
      c=1: S1 accepted, next_q=220000 >= 196608 (skips c=2).
      c=3: S2 accepted (220000 < 262144), next_q=330000 >= 327680 (skips c=4). t=4, arrival_q=7, f=7, rel=8, ret=9.
      c=5: S3 accepted (330000 < 393216), next_q=440000. t=6, arrival_q=9, f=9, rel=10, ready=11 -> ret=11.
      Wait stalls c=1..10 (10 cycles), finishes c=11, retires c=12.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=2 * 65536,
        dram_service_q16=0,
        sm_sector_q16=20000,
        sm_line_q16=90000,
    )
    cases: list[FixtureCase] = []
    for name, lane_stride, exp_cycles, exp_dep in (
        ("mem_sm_line_1line", 32, 10, 8),
        ("mem_sm_line_4lines", 128, 12, 10),
    ):
        plan = make_plan(
            labels={"case": name},
            buffers={"buf": make_buffer(0, 1024)},
            templates={
                "T": make_template(
                    roles=[
                        make_role(
                            1,
                            [
                                op_load(bytes=4, lanes=4, address=make_address(lane=lane_stride), token="t0"),
                                op_wait(["t0"]),
                            ],
                        )
                    ]
                )
            },
            grids=[make_grid("g0", "T")],
        )
        expected = _output(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=exp_dep)}],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
            memory=_memory(useful_bytes=16, load_sectors=4, l2_misses=4, dram_read_sectors=4),
        )
        cases.append(FixtureCase(name, plan, profile, expected))
    return cases


def fixture_mem_sm_port_multi_cycle_and_retry() -> FixtureCase:
    """Multi-cycle sm_sector_q16=200000 (>65536) throttles between accepts; retries leave next_q unchanged.

    Derivation (l2_mshrs=1, dram_latency=2, sm_sector_q16=200000, sectors [0,128,256]):
    - c=0: 0 accepted -> next_q=200000 (~3.05 cycles). t=1, f=4, rel=5, ret=6.
    - c=1,2: 200000 >= (now+1)*65536 -> throttled (no retry).
    - c=3: tries 128 -> rejected (release=5 > arrival=4) -> retry_cycle=4, retries=1, next_q stays 200000.
    - c=4: 128 accepted -> next_q = max(200000, 4*65536) + 200000 = 462144 (~7.05 cycles). t=5, f=8, rel=9, ret=10.
    - c=5,6: 462144 >= (now+1)*65536 -> throttled.
    - c=7: tries 256 -> rejected (release=9 > arrival=8) -> retry_cycle=8, retries=2, next_q stays 462144.
    - c=8: 256 accepted -> t=9, f=12, rel=13, ready=14 -> ret=14.
    - Wait stalls c=1..13 (13 cycles), finishes c=14, retires c=15.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=1,
        l2_merge_limit=4,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=2 * 65536,
        dram_service_q16=0,
        sm_sector_q16=200000,
        sm_line_q16=0,
    )
    plan = make_plan(
        labels={"case": "mem_sm_port_multi_cycle_and_retry"},
        buffers={"buf": make_buffer(0, 1024)},
        templates={
            "T": make_template(
                roles=[make_role(1, [op_load(bytes=4, lanes=3, address=make_address(lane=128), token="t0"), op_wait(["t0"])])]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=15,
        grids=[{"start": 0, "end": 15}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=13)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_misses=3, retries=2, dram_read_sectors=3),
    )
    return FixtureCase("mem_sm_port_multi_cycle_and_retry", plan, profile, expected)


def fixture_mem_dram_row_window_interleave_pair() -> list[FixtureCase]:
    """dram_row_window=0 vs 4 on interleaved 2-CTA rows (0,1,2) plus scattered distinct rows (3,4).

    Derivation (dram_banks=1, dram_row_bytes=256, dram_latency=4, dram_service=2, dram_row_miss=10):
    - g0 (T_interleave, 2 CTAs x 3 warps, cta_dispatch_q16=32768 -> both admitted c=0):
      c=0 submits [0(R0), 256(R1), 512(R2), 128(R0), 384(R1), 640(R2)]:
      First 3 miss -> tail=18, 30, 42 (returns 20, 32, 44). CTA0 dep = 19+31+43 = 93.
      - window=0: CTA1 misses all 3 -> tail=54, 66, 78 (returns 56, 68, 80). CTA1 dep = 55+67+79 = 201 (total dep=294), g0.end=81.
      - window=4: active=[(0,0,18),(0,1,30),(0,2,42)] -> CTA1 hits all 3! tail=44, 46, 48 (returns 46, 48, 50). CTA1 dep = 45+47+49 = 141 (total dep=234), g0.end=51.
    - g1 (T_scatter, 1 CTA admitted c=1): c=1 submits [768(R3), 1024(R4)] (both miss in both modes):
      - window=0: tail=90, 102 -> ret=104 (dep=102), g1.end=105.
      - window=4: active holds (0,0),(0,1),(0,2) at c=1, so R3 & R4 miss -> tail=60, 72 -> ret=74 (dep=72), g1.end=75.
    """
    profile_base = dict(
        sms=1,
        partitions_per_sm=1,
        max_blocks_per_sm=4,
        max_warps_per_sm=8,
        regs_per_sm=2048,
        cta_dispatch_q16=32768,
        issue_per_partition=8,
        units={"u0": {"scope": "partition", "count": 8, "interval": 1, "latency": 1}},
        l2_partitions=1,
        l2_sets=16,
        l2_ways=4,
        l2_mshrs=16,
        l2_merge_limit=4,
        l2_lookup_queue=16,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=8192,
        dram_banks=1,
        dram_row_bytes=256,
        dram_row_miss_q16=10 * 65536,
    )
    cases: list[FixtureCase] = []
    for name, win, exp_cycles, g0_end, g1_end, dep0, dep1 in (
        ("mem_dram_row_window_0_thrash", 0, 105, 81, 105, 294, 102),
        ("mem_dram_row_window_4_batch", 4, 75, 51, 75, 234, 72),
    ):
        profile = make_profile(**profile_base, dram_row_window=win)
        plan = make_plan(
            labels={"case": name},
            buffers={"buf": make_buffer(0, 2048)},
            templates={
                "T_interleave": make_template(
                    threads=96,
                    roles=[make_role(3, [op_load(bytes=4, lanes=1, address=make_address(cta=128, warp=256), token="t0"), op_wait(["t0"])])],
                ),
                "T_scatter": make_template(
                    threads=32,
                    roles=[make_role(1, [op_load(bytes=4, lanes=2, address=make_address(offset=768, lane=256), token="t0"), op_wait(["t0"])])],
                ),
            },
            grids=[
                make_grid("g0", "T_interleave", stream=0, ctas=2),
                make_grid("g1", "T_scatter", stream=1, ctas=1),
            ],
        )
        expected = _output(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": g0_end}, {"start": 1, "end": g1_end}],
            templates=[
                {"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=6, dependency=dep0)},
                {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=dep1)},
            ],
            ctas_per_sm=[3],
            peak_resident_ctas=3,
            memory=_memory(useful_bytes=32, load_sectors=8, l2_misses=8, dram_read_sectors=8),
        )
        cases.append(FixtureCase(name, plan, profile, expected))
    return cases


def fixture_mem_dram_row_window_expiry() -> FixtureCase:
    """Active-row entry expires at exact done_q <= arrival_q boundary after an idle gap.

    Derivation (dram_row_window=4, dram_banks=1, row_bytes=256, lat=4, svc=2, row_miss=10):
    - c=0: load(0, row 0) -> t=1, arrival_q=6, tail=18 -> active=[(0,0,18*65536)], ret=20.
    - c=1: load(256, row 1) -> t=2, arrival_q=7, open_row becomes 1, tail=30 -> active=[(0,0,18*65536),(0,1,30*65536)], ret=32.
    - c=2: issue(u1, latency=10) -> gap token visible at c=12.
    - c=3..11: load(128, row 0, after=[gap]) stalls on dep (9 cycles).
    - c=12: load(128) runs -> t=13, arrival_q=(13+1)+4 = 18*65536.
      Prune done_q <= 18*65536 removes (0,0,18*65536) at exact equality -> MISS!
      open_row becomes 0, tail = max(30,18)+10+2 = 42 -> ready=44, ret=44.
    - c=13..43: wait(t0,t1,t2) stalls 31 cycles (dep total 40). Finishes c=44, retires c=45.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        units={
            "u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 1},
            "u1": {"scope": "partition", "count": 1, "interval": 1, "latency": 10},
        },
        l2_partitions=1,
        l2_sets=16,
        l2_ways=4,
        l2_mshrs=4,
        l2_lookup_queue=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
        dram_banks=1,
        dram_row_bytes=256,
        dram_row_miss_q16=10 * 65536,
        dram_row_window=4,
    )
    plan = make_plan(
        labels={"case": "mem_dram_row_window_expiry"},
        buffers={"buf": make_buffer(0, 1024)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(unit="u0", bytes=4, lanes=1, address=make_address(offset=0), token="t0"),
                            op_load(unit="u0", bytes=4, lanes=1, address=make_address(offset=256), token="t1"),
                            op_issue(unit="u1", token="gap"),
                            op_load(unit="u0", bytes=4, lanes=1, address=make_address(offset=128), after=["gap"], token="t2"),
                            op_wait(["t0", "t1", "t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=45,
        grids=[{"start": 0, "end": 45}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=40)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_misses=3, dram_read_sectors=3),
    )
    return FixtureCase("mem_dram_row_window_expiry", plan, profile, expected)


def fixture_mem_l2_mshrs_512() -> FixtureCase:
    """l2_mshrs=512 handles 320 concurrent read misses (>255) across 10 loop iterations with 0 retries.

    Derivation (l2_mshrs=512, l2_sets=1024, dram_latency=500, sm_sector_q16=2048):
    - Each loop iter i=0..9 issues 1 load (token=None) hitting 32 distinct sets (4096*i + 128*lane) -> 320 misses.
    - All 32 sectors of iter i submit during cycle i (lookup 1..320 across c=0..9). Warp finishes in phase 6 of c=9 (dep=0).
    - Iter 9 sector 31 has t=320, arrival_q=821, fill=821, f=821, rel=822, ready=823 -> last sector returns in phase 1 of c=823.
    - Pending memory ops hit 0 in phase 1 of c=823, so CTA retires immediately in phase 2 of c=823; cycles=823.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=1024,
        l2_ways=1,
        l2_mshrs=512,
        l2_merge_limit=4,
        l2_lookup_queue=512,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=500 * 65536,
        dram_service_q16=0,
        sm_sector_q16=2048,
        sm_queue_sectors=32,
    )
    plan = make_plan(
        labels={"case": "mem_l2_mshrs_512"},
        buffers={"buf": make_buffer(0, 65536)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_loop(
                                10,
                                [op_load(bytes=4, lanes=32, address=make_address(lane=128, loop=[4096]))],
                            ),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=823,
        grids=[{"start": 0, "end": 823}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=10, dependency=0)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=1280, load_sectors=320, l2_misses=320, retries=0, dram_read_sectors=320),
    )
    return FixtureCase("mem_l2_mshrs_512", plan, profile, expected)


def fixture_mem_sm_line_per_instruction() -> FixtureCase:
    """new_line resets per instruction even when consecutive ops touch the same 128-byte line.

    Derivation (sm_sector_q16=20000, sm_line_q16=90000, dram_latency=2):
    - op0 (offset=0, line 0): c=0 grants & submits (new_line=True) -> next_q=110000 (<131072).
    - op1 (offset=32, line 0): c=1 grants & submits (new_line=True again) -> next_q=220000 (>=196608).
    - op2 (offset=64, line 0): c=2 grants into FIFO, throttled by next_q=220000 until c=3.
      (If prev_line leaked across ops, next_q would be 130000 < 196608 and op2 would submit at c=2 -> cycles=9.)
    - c=3: op2 submits -> t=4, arrival_q=7, f=7, rel=8, ready=9 -> ret=9.
    - c=0..2 issued=3, c=3..8 wait dep=6, finishes c=9, retires c=10.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=2 * 65536,
        dram_service_q16=0,
        sm_sector_q16=20000,
        sm_line_q16=90000,
    )
    plan = make_plan(
        labels={"case": "mem_sm_line_per_instruction"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(bytes=4, lanes=1, address=make_address(offset=0)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=32)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=64), token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=10,
        grids=[{"start": 0, "end": 10}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=6)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_misses=3, dram_read_sectors=3),
    )
    return FixtureCase("mem_sm_line_per_instruction", plan, profile, expected)


def fixture_mem_dram_row_window_mru_eviction() -> FixtureCase:
    """dram_row_window=2 MRU refresh on row hit keeps R0 active when R2 evicts R1.

    Derivation (dram_banks=1, dram_row_bytes=512, lat=10, svc=2, row_miss=10, window=2, l2_sets=16):
    Six distinct L2 lines in rows R0=[0,128,256], R1=[512,640], R2=[1024] miss L2 on c=0..5 (0 retries):
    - c=0 op0 (0, R0): t=1, arr_q=12 -> miss, open=0, tail=24, active=[(0,0,24)].
    - c=1 op1 (512, R1): t=2, arr_q=13 -> miss, open=1, tail=36, active=[(0,0,24),(0,1,36)].
    - c=2 op2 (128, R0): t=3, arr_q=14 -> hit in active, tail=38, MRU active=[(0,1,36),(0,0,38)].
    - c=3 op3 (1024, R2): t=4, arr_q=15 -> miss, open=2, tail=50, pop (0,1), active=[(0,0,38),(0,2,50)].
    - c=4 op4 (256, R0): t=5, arr_q=16 -> hit in active (MRU preserved R0), tail=52, active=[(0,2,50),(0,0,52)].
    - c=5 op5 (640, R1): t=6, arr_q=17 -> miss (R1 was evicted), open=1, tail=64 -> f=64, rel=65, ready=66.
    - c=0..5 issued=6, c=6..65 wait(t5) dep=60, finishes c=66, retires c=67. (Non-MRU FIFO yields cycles=77.)
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=16,
        l2_ways=1,
        l2_mshrs=8,
        l2_merge_limit=4,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
        dram_banks=1,
        dram_row_bytes=512,
        dram_row_miss_q16=10 * 65536,
        dram_row_window=2,
    )
    plan = make_plan(
        labels={"case": "mem_dram_row_window_mru_eviction"},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template(
                roles=[
                    make_role(
                        1,
                        [
                            op_load(bytes=4, lanes=1, address=make_address(offset=0)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=512)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=128)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=1024)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=256)),
                            op_load(bytes=4, lanes=1, address=make_address(offset=640), token="t5"),
                            op_wait(["t5"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=67,
        grids=[{"start": 0, "end": 67}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=6, dependency=60)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=24, load_sectors=6, l2_misses=6, dram_read_sectors=6),
    )
    return FixtureCase("mem_dram_row_window_mru_eviction", plan, profile, expected)


def all_valid_fixtures() -> list[FixtureCase]:
    """Return all deterministic fixtures expected to succeed."""
    cases: list[FixtureCase] = [
        fixture_two_grids_last_cta_slot(),
        fixture_grid_skip_backfill(),
        *fixture_wave_break_small_pair(),
        *fixture_wave_break_170sm_pair(),
        fixture_partial_final_warp(),
        fixture_reg_alloc_rounding(),
        fixture_smem_reserved_occupancy(),
        fixture_occupancy_tie_break(),
        *fixture_per_partition_regs_pair(),
        fixture_mixed_template_partition_placement(),
        fixture_pipelined_unit(),
        fixture_same_edge_reuse(),
        fixture_barrier_subset_and_release(),
        fixture_barrier_multi_generation(),
        fixture_barrier_in_loop(),
        *fixture_barrier_per_warp_scaling_triple(),
        *fixture_graph_launch_delay_pair(),
        fixture_loop_per_iteration_tokens(),
        fixture_loop_stale_completion(),
        *fixture_arbitration_pair(),
        fixture_cross_stream_and_same_stream(),
        fixture_cta_dispatch_q16(),
        fixture_dispatch_q16_86000(),
        *fixture_dispatch_q16_32768_and_idle_gap(),
        fixture_grid_and_cta_launch_cycles(),
        fixture_empty_program_role(),
        fixture_mem_cold_load_miss(),
        fixture_mem_hit_after_miss(),
        fixture_mem_coalesce_and_repeat(),
        fixture_mem_partial_final_warp_lanes(),
        fixture_mem_lookup_queue_retry(),
        fixture_mem_mshr_exhaustion_retry(),
        fixture_mem_merge_limit_retry(),
        fixture_mem_dirty_eviction_writeback(),
        fixture_mem_port_capacity_stall(),
        fixture_mem_sm_sector_q16(),
        fixture_mem_two_sms_same_cycle_order(),
        fixture_mem_implicit_token_gates_retirement(),
        fixture_mem_loop_stale_completion(),
        *fixture_mem_xor7_vs_linear_pair(),
        *fixture_mem_contiguous_vs_permuted_pair(),
        fixture_mem_partial_store_unfilled_then_read_miss(),
        fixture_mem_two_partial_stores_union_full_then_read_hit(),
        fixture_mem_dirty_partial_sector_writeback(),
        fixture_mem_partial_store_from_partial_final_warp(),
        fixture_mem_writeback_entries_retry(),
        *fixture_mem_dram_row_hit_vs_miss_pair(),
        *fixture_mem_dram_bank_interleave_pair(),
        *fixture_mem_sm_line_q16_pair(),
        fixture_mem_sm_line_per_instruction(),
        fixture_mem_sm_port_multi_cycle_and_retry(),
        *fixture_mem_dram_row_window_interleave_pair(),
        fixture_mem_dram_row_window_expiry(),
        fixture_mem_dram_row_window_mru_eviction(),
        fixture_mem_l2_mshrs_512(),
    ]
    return cases


def deadlock_fixtures() -> list[FixtureCase]:
    """Return legal plan fixtures expected to fail with deadlock."""
    return [
        fixture_deadlock_barrier_mismatch(),
        fixture_deadlock_throttled_dispatch_1grid(),
        fixture_deadlock_throttled_dispatch_2grids(),
    ]
