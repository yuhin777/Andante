"""Deterministic discrete-event GPU simulator with shared links, queues, and DAG execution."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import heapq
from math import ceil, isfinite
from typing import Any

from .cache_sim import AccessPattern, L2WorkingSetState, analyze_access_pattern
from .hardware_model import BoardConfig
from .services import (
    alu_cycles,
    index_transform_cycles,
    launch_cycles,
    mma_cycles,
    selection_cycles,
    sfu_cycles,
    validate_calibration_card,
)


def _nonneg_num(value: int | float, name: str) -> int | float:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Expected non-negative finite {name}, got {value!r}")
    return value


def _pos_num(value: int | float, name: str) -> int | float:
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {name}, got {value!r}")
    return value


def _pos_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer {name}, got {value!r}")
    return value


def _nonneg_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative integer {name}, got {value!r}")
    return value


class DESEngine:
    """Deterministic next-event discrete-event simulation kernel using heapq."""

    def __init__(self) -> None:
        self.now: int | float = 0
        self._seq: int = 0
        self._queue: list[tuple[int | float, int, int, Callable[[], None]]] = []
        self.steps: int = 0
        self.max_steps: int | None = None

    def schedule_at(
        self,
        time: int | float,
        callback: Callable[[], None],
        priority: int = 0,
    ) -> int:
        """Schedule callback at absolute simulation time >= self.now."""
        _nonneg_num(time, "time")
        if time < self.now:
            raise ValueError(f"Cannot schedule event in the past ({time} < {self.now})")
        seq = self._seq
        self._seq += 1
        heapq.heappush(self._queue, (time, priority, seq, callback))
        return seq

    def schedule_after(
        self,
        delay: int | float,
        callback: Callable[[], None],
        priority: int = 0,
    ) -> int:
        """Schedule callback after relative delay >= 0."""
        _nonneg_num(delay, "delay")
        return self.schedule_at(self.now + delay, callback, priority=priority)

    def run(self, until: int | float | None = None) -> int | float:
        """Process events in deterministic (time, priority, seq) order."""
        if until is not None:
            _nonneg_num(until, "until")
        while self._queue:
            next_time = self._queue[0][0]
            if until is not None and next_time > until:
                break
            time, _, _, callback = heapq.heappop(self._queue)
            self.now = time
            self.steps += 1
            if self.max_steps is not None and self.steps > self.max_steps:
                raise RuntimeError(
                    f"DESEngine exceeded {self.max_steps} events at t={self.now}"
                )
            callback()
        return self.now


class ResourcePool:
    """Finite-capacity hardware resource pool with FCFS/priority arbitration and II gating."""

    def __init__(
        self,
        engine: DESEngine,
        name: str,
        capacity: int,
        policy: str = "fcfs",
        min_grant_interval: int | float = 0,
    ) -> None:
        _pos_int(capacity, f"ResourcePool({name!r}).capacity")
        if policy not in ("fcfs", "priority"):
            raise ValueError(f"Unsupported arbitration policy {policy!r}")
        _nonneg_num(min_grant_interval, f"ResourcePool({name!r}).min_grant_interval")

        self.engine = engine
        self.name = name
        self.capacity = capacity
        self.policy = policy
        self.min_grant_interval = min_grant_interval

        self._in_use: int = 0
        self._wait_seq: int = 0
        self._waiters: list[tuple[int, int, int | float, int, Callable[[], None]]] = []
        self._last_flush: int | float = 0
        self._next_grant_time: int | float = 0
        self._dispatch_pending_at: int | float | None = None

        self.grants: int = 0
        self.busy_time: float = 0.0
        self.wait_time: float = 0.0
        self.peak_in_use: int = 0
        self.peak_waiters: int = 0

    def _flush(self, now: int | float) -> None:
        if now > self._last_flush:
            self.busy_time += (now - self._last_flush) * self._in_use
            self._last_flush = now

    def acquire(
        self,
        on_grant: Callable[[], None],
        priority: int = 0,
        count: int = 1,
    ) -> None:
        """Request count resource units; invoke on_grant when granted."""
        _pos_int(count, "count")
        if count > self.capacity:
            raise ValueError(
                f"Requested {count} units exceeds capacity {self.capacity} of {self.name!r}"
            )
        self._flush(self.engine.now)
        pri_key = 0 if self.policy == "fcfs" else priority
        seq = self._wait_seq
        self._wait_seq += 1
        heapq.heappush(self._waiters, (pri_key, seq, self.engine.now, count, on_grant))
        self.peak_waiters = max(self.peak_waiters, len(self._waiters))
        self._dispatch()

    def release(self, count: int = 1) -> None:
        """Release count resource units back to the pool."""
        _pos_int(count, "count")
        self._flush(self.engine.now)
        if count > self._in_use:
            raise ValueError(
                f"Cannot release {count} units from {self.name!r} with {self._in_use} in use"
            )
        self._in_use -= count
        self._dispatch()

    def _dispatch(self) -> None:
        now = self.engine.now
        self._flush(now)
        while self._waiters and self._in_use + self._waiters[0][3] <= self.capacity:
            if now < self._next_grant_time:
                target = self._next_grant_time
                if self._dispatch_pending_at is None or target < self._dispatch_pending_at:
                    self._dispatch_pending_at = target
                    self.engine.schedule_at(target, lambda t=target: self._on_wakeup(t))
                break
            _, _, enq_time, count, on_grant = heapq.heappop(self._waiters)
            self._in_use += count
            self.grants += 1
            self.wait_time += now - enq_time
            self.peak_in_use = max(self.peak_in_use, self._in_use)
            if self.min_grant_interval > 0:
                self._next_grant_time = now + self.min_grant_interval
            self.engine.schedule_after(0, on_grant)

    def _on_wakeup(self, scheduled_time: int | float) -> None:
        if self._dispatch_pending_at == scheduled_time:
            self._dispatch_pending_at = None
        self._dispatch()

    def utilization(self, total_cycles: int | float) -> float:
        """Return average fraction of pool capacity busy over [0, total_cycles]."""
        if total_cycles <= 0:
            return 0.0
        self._flush(max(self.engine.now, total_cycles))
        return min(1.0, self.busy_time / (self.capacity * total_cycles))


class BoundedQueue:
    """Finite-capacity FIFO queue modeling backpressure (put block) and starvation (get block)."""

    def __init__(self, engine: DESEngine, name: str, capacity: int) -> None:
        _pos_int(capacity, f"BoundedQueue({name!r}).capacity")
        self.engine = engine
        self.name = name
        self.capacity = capacity

        self._items: deque[Any] = deque()
        self._put_waiters: deque[tuple[Any, Callable[[], None], int | float]] = deque()
        self._get_waiters: deque[tuple[Callable[[Any], None], int | float]] = deque()
        self._last_flush: int | float = 0

        self.entry_cycles: float = 0.0
        self.full_cycles: float = 0.0
        self.producer_stall_cycles: float = 0.0
        self.empty_wait_cycles: float = 0.0
        self.peak_occupancy: int = 0
        self.total_puts: int = 0
        self.total_gets: int = 0

    def _flush(self, now: int | float) -> None:
        if now > self._last_flush:
            dt = now - self._last_flush
            occ = len(self._items)
            self.entry_cycles += occ * dt
            if occ >= self.capacity:
                self.full_cycles += dt
            self._last_flush = now

    def put(self, item: Any, on_done: Callable[[], None]) -> None:
        """Enqueue item; blocks producer until space exists."""
        now = self.engine.now
        self._flush(now)
        if not self._items and self._get_waiters:
            on_item, get_enq = self._get_waiters.popleft()
            self.empty_wait_cycles += now - get_enq
            self.total_puts += 1
            self.total_gets += 1
            self.peak_occupancy = max(self.peak_occupancy, 1)
            self.engine.schedule_after(0, on_done)
            self.engine.schedule_after(0, lambda it=item, cb=on_item: cb(it))
            return
        if len(self._items) < self.capacity:
            self._items.append(item)
            self.total_puts += 1
            self.peak_occupancy = max(self.peak_occupancy, len(self._items))
            self.engine.schedule_after(0, on_done)
            return
        self._put_waiters.append((item, on_done, now))

    def get(self, on_item: Callable[[Any], None]) -> None:
        """Dequeue item; blocks consumer while queue is empty."""
        now = self.engine.now
        self._flush(now)
        if self._items:
            item = self._items.popleft()
            self.total_gets += 1
            self.engine.schedule_after(0, lambda it=item, cb=on_item: cb(it))
            if self._put_waiters:
                p_item, p_done, p_enq = self._put_waiters.popleft()
                self.producer_stall_cycles += now - p_enq
                self._items.append(p_item)
                self.total_puts += 1
                self.peak_occupancy = max(self.peak_occupancy, len(self._items))
                self.engine.schedule_after(0, p_done)
            return
        self._get_waiters.append((on_item, now))


@dataclass
class _ActiveTransfer:
    remaining_bytes: float
    on_done: Callable[[], None]


class SharedBandwidthLink:
    """Exact processor-sharing bandwidth link conserving total bytes/cycle."""

    def __init__(
        self,
        engine: DESEngine,
        name: str,
        bytes_per_cycle: float,
        base_latency_cycles: int | float = 0,
    ) -> None:
        _pos_num(bytes_per_cycle, f"SharedBandwidthLink({name!r}).bytes_per_cycle")
        _nonneg_num(base_latency_cycles, f"SharedBandwidthLink({name!r}).base_latency_cycles")
        self.engine = engine
        self.name = name
        self.bytes_per_cycle = float(bytes_per_cycle)
        self.base_latency_cycles = base_latency_cycles

        self._active: list[_ActiveTransfer] = []
        self._last_update: int | float = 0
        self._epoch: int = 0

        self.total_requests: int = 0
        self.total_submitted_bytes: float = 0.0
        self.delivered_bytes: float = 0.0
        self.active_time: float = 0.0
        self.peak_concurrent_transfers: int = 0

    def submit(self, num_bytes: int | float, on_done: Callable[[], None]) -> None:
        """Submit a transfer of num_bytes over the link; invoke on_done on completion."""
        _nonneg_num(num_bytes, f"SharedBandwidthLink({self.name!r}).num_bytes")
        self.total_requests += 1
        if num_bytes == 0:
            self.engine.schedule_after(0, on_done)
            return
        self.total_submitted_bytes += float(num_bytes)
        if self.base_latency_cycles == 0:
            self._join(float(num_bytes), on_done)
        else:
            self.engine.schedule_after(
                self.base_latency_cycles,
                lambda b=float(num_bytes), cb=on_done: self._join(b, cb),
                priority=-1,
            )

    def _advance(self, now: int | float) -> None:
        if self._active and now > self._last_update:
            dt = now - self._last_update
            n_active = len(self._active)
            share_rate = self.bytes_per_cycle / n_active
            drained = dt * share_rate
            for tr in self._active:
                tr.remaining_bytes -= drained
                # A residual below one byte is not an observable transfer. Float
                # division of a non-dividing size can leave ~1e-9 B while time
                # has already stopped advancing, which would reschedule forever.
                if tr.remaining_bytes < 1.0:
                    tr.remaining_bytes = 0.0
            self.delivered_bytes += dt * self.bytes_per_cycle
            self.active_time += dt
        self._last_update = now

    def _join(self, num_bytes: float, on_done: Callable[[], None]) -> None:
        now = self.engine.now
        self._advance(now)
        self._active.append(_ActiveTransfer(remaining_bytes=num_bytes, on_done=on_done))
        self.peak_concurrent_transfers = max(self.peak_concurrent_transfers, len(self._active))
        self._reschedule()

    def _reschedule(self) -> None:
        self._epoch += 1
        still_active: list[_ActiveTransfer] = []
        for tr in self._active:
            if tr.remaining_bytes <= 0.0:
                self.engine.schedule_after(0, tr.on_done)
            else:
                still_active.append(tr)
        self._active = still_active
        if not self._active:
            return
        share_rate = self.bytes_per_cycle / len(self._active)
        min_rem = min(tr.remaining_bytes for tr in self._active)
        dt = min_rem / share_rate
        if dt > 0.0 and abs(dt - round(dt)) < 1e-12:
            dt = round(dt)
        if dt <= 0.0:
            raise RuntimeError(
                f"SharedBandwidthLink({self.name!r}) would reschedule with non-positive "
                f"delay {dt} and {min_rem} bytes still active"
            )
        epoch = self._epoch
        self.engine.schedule_after(dt, lambda ep=epoch: self._on_tick(ep), priority=-1)

    def _on_tick(self, epoch: int) -> None:
        if epoch != self._epoch:
            return
        self._advance(self.engine.now)
        self._reschedule()

    def utilization(self, total_cycles: int | float) -> float:
        if total_cycles <= 0:
            return 0.0
        return min(1.0, self.active_time / total_cycles)


@dataclass(frozen=True)
class TileWorkItem:
    """Per-CTA heterogeneous compute and memory work descriptor."""

    item_id: int | str = 0
    mma_flops: int = 0
    mma_precision: str = "bf16_k16"
    sfu_ops: int = 0
    alu_ops: int = 0
    selection_rows: int = 0
    selection_candidates: int = 0
    selection_k: int = 0
    selection_mode: str = "radix_topk"
    index_rows: int = 0
    index_k: int = 0
    index_buckets: int = 0
    index_mode: str = "page_map"
    read_bytes: int = 0
    write_bytes: int = 0
    access_pattern: AccessPattern | None = None
    num_panels: int = 1
    compute_cycles_override: int | None = None

    def __post_init__(self) -> None:
        _nonneg_int(self.mma_flops, "mma_flops")
        _nonneg_int(self.sfu_ops, "sfu_ops")
        _nonneg_int(self.alu_ops, "alu_ops")
        _nonneg_int(self.selection_rows, "selection_rows")
        _nonneg_int(self.selection_candidates, "selection_candidates")
        _nonneg_int(self.selection_k, "selection_k")
        _nonneg_int(self.index_rows, "index_rows")
        _nonneg_int(self.index_k, "index_k")
        _nonneg_int(self.index_buckets, "index_buckets")
        _nonneg_int(self.read_bytes, "read_bytes")
        _nonneg_int(self.write_bytes, "write_bytes")
        _pos_int(self.num_panels, "num_panels")
        if self.compute_cycles_override is not None:
            _nonneg_int(self.compute_cycles_override, "compute_cycles_override")


@dataclass(frozen=True)
class OperatorStage:
    """High-level operator DAG node with occupancy, work, buffering, and dependencies."""

    name: str
    after: tuple[str, ...] = ()
    launch_mode: str = "kernel"
    threads_per_cta: int = 128
    regs_per_thread: int = 64
    smem_bytes: int = 0
    num_ctas: int = 1
    work_items: tuple[TileWorkItem, ...] | list[TileWorkItem] | None = None
    mma_flops: int = 0
    mma_precision: str = "bf16_k16"
    sfu_ops: int = 0
    alu_ops: int = 0
    selection_rows: int = 0
    selection_candidates: int = 0
    selection_k: int = 0
    selection_mode: str = "radix_topk"
    index_rows: int = 0
    index_k: int = 0
    index_buckets: int = 0
    index_mode: str = "page_map"
    read_bytes: int = 0
    write_bytes: int = 0
    access_pattern: AccessPattern | None = None
    read_buffer: str | None = None
    write_buffer: str | None = None
    pin_write_onchip_sram: bool = False
    reuse_factor: float = 1.0
    num_panels: int = 1
    panel_buffer_depth: int = 1
    use_andante_k64: bool = False
    use_andante_selector: bool = False
    compute_cycles_override: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Stage name must be a non-empty string, got {self.name!r}")
        if self.launch_mode not in ("none", "kernel", "graph_node", "cooperative"):
            raise ValueError(f"Unsupported launch_mode {self.launch_mode!r}")
        _pos_int(self.threads_per_cta, f"{self.name}.threads_per_cta")
        _nonneg_int(self.regs_per_thread, f"{self.name}.regs_per_thread")
        _nonneg_int(self.smem_bytes, f"{self.name}.smem_bytes")
        _pos_int(self.num_ctas, f"{self.name}.num_ctas")
        _pos_int(self.num_panels, f"{self.name}.num_panels")
        _pos_int(self.panel_buffer_depth, f"{self.name}.panel_buffer_depth")
        _pos_num(self.reuse_factor, f"{self.name}.reuse_factor")
        if self.work_items is not None and len(self.work_items) == 0:
            raise ValueError(f"Stage {self.name!r} work_items cannot be empty")

    def resolve_items(self) -> list[TileWorkItem]:
        if self.work_items is not None:
            return list(self.work_items)
        base = TileWorkItem(
            item_id=0,
            mma_flops=self.mma_flops,
            mma_precision=self.mma_precision,
            sfu_ops=self.sfu_ops,
            alu_ops=self.alu_ops,
            selection_rows=self.selection_rows,
            selection_candidates=self.selection_candidates,
            selection_k=self.selection_k,
            selection_mode=self.selection_mode,
            index_rows=self.index_rows,
            index_k=self.index_k,
            index_buckets=self.index_buckets,
            index_mode=self.index_mode,
            read_bytes=self.read_bytes,
            write_bytes=self.write_bytes,
            access_pattern=self.access_pattern,
            num_panels=self.num_panels,
            compute_cycles_override=self.compute_cycles_override,
        )
        return [
            TileWorkItem(
                item_id=i,
                mma_flops=base.mma_flops,
                mma_precision=base.mma_precision,
                sfu_ops=base.sfu_ops,
                alu_ops=base.alu_ops,
                selection_rows=base.selection_rows,
                selection_candidates=base.selection_candidates,
                selection_k=base.selection_k,
                selection_mode=base.selection_mode,
                index_rows=base.index_rows,
                index_k=base.index_k,
                index_buckets=base.index_buckets,
                index_mode=base.index_mode,
                read_bytes=base.read_bytes,
                write_bytes=base.write_bytes,
                access_pattern=base.access_pattern,
                num_panels=base.num_panels,
                compute_cycles_override=base.compute_cycles_override,
            )
            for i in range(self.num_ctas)
        ]


@dataclass(frozen=True)
class StageSummary:
    name: str
    start: int
    end: int
    cycles: int
    launch_cycles: int
    ctas: int
    ctas_per_sm: int
    waves: int
    dram_read_bytes: float
    dram_write_bytes: float
    l2_hit_bytes: float
    issued_sector_bytes: int
    useful_bytes: int
    backpressure_stall_cycles: float
    starvation_cycles: float


@dataclass(frozen=True)
class SimulationSummary:
    complete_cycles: int
    stages: Mapping[str, StageSummary]
    overlap_cycles: int
    compute_only_cycles: int
    memory_only_cycles: int
    backpressure_stall_cycles: float
    starvation_cycles: float
    dram_read_bytes: float
    dram_write_bytes: float
    l2_hit_bytes: float
    issued_sector_bytes: int
    useful_bytes: int
    resource_utilization: Mapping[str, float]


def _interval_union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((a, b) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _union_length(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def _intersection_length(
    a_list: list[tuple[int, int]],
    b_list: list[tuple[int, int]],
) -> int:
    i = 0
    j = 0
    total = 0
    while i < len(a_list) and j < len(b_list):
        a0, a1 = a_list[i]
        b0, b1 = b_list[j]
        lo = max(a0, b0)
        hi = min(a1, b1)
        if hi > lo:
            total += hi - lo
        if a1 < b1:
            i += 1
        else:
            j += 1
    return total


def _split_even(total: int, parts: int) -> list[int]:
    if parts <= 0:
        return []
    q, r = divmod(total, parts)
    return [q + (1 if i < r else 0) for i in range(parts)]


def _split_even_float(total: float, parts: int) -> list[float]:
    if parts <= 0:
        return []
    return [total / parts] * parts


class TilePipeline:
    """Async multi-panel producer-consumer pipeline for one CTA on one SM."""

    def __init__(
        self,
        engine: DESEngine,
        name: str,
        panel_buffer_depth: int,
        l2_link: SharedBandwidthLink,
        dram_link: SharedBandwidthLink,
        compute_intervals: list[tuple[int, int]],
        memory_intervals: list[tuple[int, int]],
    ) -> None:
        self.engine = engine
        self.name = name
        self.panel_buffer_depth = _pos_int(panel_buffer_depth, "panel_buffer_depth")
        self.l2_link = l2_link
        self.dram_link = dram_link
        self.compute_intervals = compute_intervals
        self.memory_intervals = memory_intervals

        self.slot_pool = ResourcePool(engine, f"{name}.panel_slots", capacity=panel_buffer_depth)
        self.ready_queue = BoundedQueue(engine, f"{name}.ready_panels", capacity=panel_buffer_depth)

    def run(
        self,
        panels: Sequence[dict[str, Any]],
        on_complete: Callable[[], None],
    ) -> None:
        """Execute producer (memory) and consumer (compute) loops over panels."""
        n = len(panels)
        if n == 0:
            self.engine.schedule_after(0, on_complete)
            return

        def produce(idx: int) -> None:
            if idx >= n:
                return
            panel = panels[idx]

            def after_slot() -> None:
                l2_bytes = float(panel.get("l2_read_bytes", 0.0))
                dram_bytes = float(panel.get("dram_read_bytes", 0.0))
                mem_start = self.engine.now
                pending_mem = (1 if l2_bytes > 0.0 else 0) + (1 if dram_bytes > 0.0 else 0)

                def after_mem() -> None:
                    if self.engine.now > mem_start:
                        self.memory_intervals.append((round(mem_start), ceil(self.engine.now)))
                    self.ready_queue.put(idx, lambda: produce(idx + 1))

                if pending_mem == 0:
                    self.ready_queue.put(idx, lambda: produce(idx + 1))
                    return

                done_count = 0

                def one_done() -> None:
                    nonlocal done_count
                    done_count += 1
                    if done_count == pending_mem:
                        after_mem()

                if l2_bytes > 0.0:
                    self.l2_link.submit(l2_bytes, one_done)
                if dram_bytes > 0.0:
                    self.dram_link.submit(dram_bytes, one_done)

            self.slot_pool.acquire(after_slot)

        def consume(idx: int) -> None:
            if idx >= n:
                on_complete()
                return

            def on_panel(_panel_idx: int) -> None:
                steps: list[tuple[ResourcePool, int]] = panels[idx].get("compute_steps", [])
                run_steps(steps, 0, lambda: finish_panel(idx))

            self.ready_queue.get(on_panel)

        def run_steps(
            steps: list[tuple[ResourcePool, int]],
            step_idx: int,
            done_cb: Callable[[], None],
        ) -> None:
            while step_idx < len(steps) and steps[step_idx][1] <= 0:
                step_idx += 1
            if step_idx >= len(steps):
                done_cb()
                return
            pool, dur = steps[step_idx]

            def on_grant() -> None:
                t0 = self.engine.now

                def on_done() -> None:
                    self.compute_intervals.append((round(t0), ceil(self.engine.now)))
                    pool.release()
                    run_steps(steps, step_idx + 1, done_cb)

                self.engine.schedule_after(dur, on_done)

            pool.acquire(on_grant)

        def finish_panel(idx: int) -> None:
            self.slot_pool.release()
            consume(idx + 1)

        produce(0)
        consume(0)


@dataclass
class _SMResources:
    sm_id: int
    tensor_core: ResourcePool
    sfu: ResourcePool
    alu: ResourcePool
    custom_pools: dict[str, ResourcePool] = field(default_factory=dict)


def _topological_validate(stages: Sequence[OperatorStage]) -> list[OperatorStage]:
    if not stages:
        raise ValueError("DAG requires at least one OperatorStage")
    by_name: dict[str, OperatorStage] = {}
    for stage in stages:
        if stage.name in by_name:
            raise ValueError(f"Duplicate stage name {stage.name!r}")
        by_name[stage.name] = stage

    for stage in stages:
        for dep in stage.after:
            if dep not in by_name:
                raise ValueError(f"Stage {stage.name!r} depends on unknown stage {dep!r}")

    indegree = {s.name: len(s.after) for s in stages}
    children: dict[str, list[str]] = {s.name: [] for s in stages}
    for s in stages:
        for dep in s.after:
            children[dep].append(s.name)

    ready = deque(s.name for s in stages if indegree[s.name] == 0)
    ordered: list[OperatorStage] = []
    while ready:
        cur = ready.popleft()
        ordered.append(by_name[cur])
        for nxt in children[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if len(ordered) != len(stages):
        raise ValueError("Stage dependency graph contains a cycle")
    return ordered


def execute_dag(
    board: BoardConfig,
    cal: Mapping[str, Any],
    stages: Sequence[OperatorStage],
    *,
    l2_state: L2WorkingSetState | None = None,
    l2_associativity_efficiency: float = 1.0,
    max_steps: int | None = None,
) -> SimulationSummary:
    """Simulate a DAG of OperatorStages on BoardConfig with shared links and SM resources."""
    if not isinstance(board, BoardConfig):
        raise TypeError("Expected a BoardConfig instance")
    validate_calibration_card(cal)
    ordered_stages = _topological_validate(stages)

    engine = DESEngine()
    engine.max_steps = max_steps
    eff_mhz = board.effective_core_mhz(cal)
    dram_rate = 1000.0 * cal["dram_read_gbs"] / eff_mhz
    l2_rate = 1000.0 * cal["l2_bw_gbs"] / eff_mhz
    dram_link = SharedBandwidthLink(
        engine,
        "dram",
        bytes_per_cycle=dram_rate,
        base_latency_cycles=round(cal["dram_latency_cycles"]),
    )
    l2_link = SharedBandwidthLink(
        engine,
        "l2",
        bytes_per_cycle=l2_rate,
        base_latency_cycles=round(cal["l2_latency_cycles"]),
    )

    k64_available = board.extensions.enabled and board.extensions.dedicated_k64
    selector_available = board.extensions.enabled and board.extensions.streaming_selector
    k64_partitions = board.extensions.k64_partitions if k64_available else board.tensor_partitions_per_sm

    sm_resources = []
    for i in range(board.sms):
        custom_pools: dict[str, ResourcePool] = {}
        if k64_available:
            custom_pools["andante_k64"] = ResourcePool(engine, f"sm{i}.andante_k64", capacity=1)
        if selector_available:
            custom_pools["andante_selector"] = ResourcePool(engine, f"sm{i}.andante_selector", capacity=1)
        sm_resources.append(
            _SMResources(
                sm_id=i,
                tensor_core=ResourcePool(engine, f"sm{i}.tensor_core", capacity=1),
                sfu=ResourcePool(engine, f"sm{i}.sfu", capacity=1),
                alu=ResourcePool(engine, f"sm{i}.alu", capacity=1),
                custom_pools=custom_pools,
            )
        )

    working_set = (
        l2_state
        if l2_state is not None
        else L2WorkingSetState(
            board.l2_capacity_bytes, associativity_efficiency=l2_associativity_efficiency
        )
    )

    stage_map = {s.name: s for s in ordered_stages}
    children: dict[str, list[str]] = {s.name: [] for s in ordered_stages}
    unmet_deps: dict[str, int] = {}
    for s in ordered_stages:
        unmet_deps[s.name] = len(s.after)
        for dep in s.after:
            children[dep].append(s.name)

    compute_intervals: list[tuple[int, int]] = []
    memory_intervals: list[tuple[int, int]] = []
    sm_slot_pools: list[ResourcePool] = []
    stage_summaries: dict[str, StageSummary] = {}
    sm_active_counts = [0] * board.sms

    def pick_sm() -> int:
        best_idx = 0
        best_cnt = sm_active_counts[0]
        for idx in range(1, board.sms):
            if sm_active_counts[idx] < best_cnt:
                best_cnt = sm_active_counts[idx]
                best_idx = idx
                if best_cnt == 0:
                    break
        return best_idx

    def run_stage(stage: OperatorStage) -> None:
        occ = board.occupancy(stage.threads_per_cta, stage.regs_per_thread, stage.smem_bytes)
        items = stage.resolve_items()
        n_ctas = len(items)
        sm_pool = ResourcePool(engine, f"{stage.name}.sm_slots", capacity=occ.max_concurrent_ctas)
        sm_slot_pools.append(sm_pool)

        stage_start = round(engine.now)
        launch_dur = 0 if stage.launch_mode == "none" else launch_cycles(board, cal, stage.launch_mode)

        stage_stats: dict[str, Any] = {
            "dram_read_bytes": 0.0,
            "dram_write_bytes": 0.0,
            "l2_hit_bytes": 0.0,
            "issued_sector_bytes": 0,
            "useful_bytes": 0,
            "backpressure_stall_cycles": 0.0,
            "starvation_cycles": 0.0,
        }

        completed_ctas = 0

        def on_stage_launch_done() -> None:
            nonlocal completed_ctas

            # Precompute per-CTA memory split once at stage start so concurrent CTAs
            # see a consistent L2 working-set snapshot without false intra-stage aliasing.
            cta_mem_plans: list[tuple[int, int, float, float, float, float]] = []
            total_stage_issued = 0
            pat_summaries = [
                analyze_access_pattern(it.access_pattern) if it.access_pattern is not None else None
                for it in items
            ]
            for it, pat_sum in zip(items, pat_summaries):
                if pat_sum is not None:
                    total_stage_issued += pat_sum.issued_sector_bytes
                else:
                    total_stage_issued += it.read_bytes

            if stage.read_buffer and total_stage_issued > 0:
                eff_reuse = stage.reuse_factor
                if any(p is not None for p in pat_summaries):
                    weighted_unique = sum(
                        (p.dram_read_bytes if p is not None else float(it.read_bytes))
                        for it, p in zip(items, pat_summaries)
                    )
                    if weighted_unique > 0:
                        eff_reuse = max(eff_reuse, total_stage_issued / weighted_unique)
                stage_l2_hit, stage_dram_read, _ = working_set.read_buffer(
                    stage.read_buffer,
                    total_stage_issued,
                    reuse_factor=eff_reuse,
                    onchip_sram_bytes=board.extensions.onchip_index_sram_bytes,
                )
                l2_frac = stage_l2_hit / total_stage_issued
                dram_frac = stage_dram_read / total_stage_issued
                for it, pat_sum in zip(items, pat_summaries):
                    if pat_sum is not None:
                        u_bytes = pat_sum.useful_bytes
                        i_bytes = pat_sum.issued_sector_bytes
                        g_scale = (
                            cal["dram_read_gbs"] / cal["dram_gather_gbs"]
                            if pat_sum.line_amplification > 1.0
                            else 1.0
                        )
                        l2_g_scale = (
                            cal["l2_bw_gbs"] / cal["l2_gather_gbs"]
                            if pat_sum.line_amplification > 1.0
                            else 1.0
                        )
                    else:
                        u_bytes = it.read_bytes
                        i_bytes = it.read_bytes
                        g_scale = 1.0
                        l2_g_scale = 1.0
                    c_l2 = i_bytes * l2_frac
                    c_dram = i_bytes * dram_frac
                    cta_mem_plans.append((u_bytes, i_bytes, c_l2, c_l2 * l2_g_scale, c_dram, c_dram * g_scale))
            else:
                total_cold_dram = 0.0
                for it, pat_sum in zip(items, pat_summaries):
                    if pat_sum is not None:
                        u_bytes = pat_sum.useful_bytes
                        i_bytes = pat_sum.issued_sector_bytes
                        c_l2 = pat_sum.l2_hit_bytes
                        c_dram = pat_sum.dram_read_bytes
                        g_scale = (
                            cal["dram_read_gbs"] / cal["dram_gather_gbs"]
                            if pat_sum.line_amplification > 1.0
                            else 1.0
                        )
                        l2_g_scale = (
                            cal["l2_bw_gbs"] / cal["l2_gather_gbs"]
                            if pat_sum.line_amplification > 1.0
                            else 1.0
                        )
                        cta_mem_plans.append((u_bytes, i_bytes, c_l2, c_l2 * l2_g_scale, c_dram, c_dram * g_scale))
                        total_cold_dram += c_dram
                    elif it.read_bytes > 0:
                        c_dram = float(it.read_bytes)
                        cta_mem_plans.append((it.read_bytes, it.read_bytes, 0.0, 0.0, c_dram, c_dram))
                        total_cold_dram += c_dram
                    else:
                        cta_mem_plans.append((0, 0, 0.0, 0.0, 0.0, 0.0))
                if total_cold_dram > 0:
                    working_set.advance_traffic(total_cold_dram)

            # Writes are the epilogue of each CTA, so each CTA submits its own
            # write when it finishes and the stage ends when the last write
            # does. Submitting the whole stage's output as one transfer after
            # every CTA had finished serialized it behind the compute instead
            # of overlapping it with the later waves. The destination and the
            # total byte count are unchanged: the link is chosen once from the
            # stage total, and the per-CTA sizes sum to that total.
            write_sizes = [it.write_bytes for it in items]
            total_write = sum(write_sizes)
            # The destination is a property of the stage total, so it is chosen
            # once before any CTA runs. The working-set registration itself
            # still happens at stage end, as it did when the whole output was
            # submitted as one transfer: registering at launch would count the
            # output as intervening traffic for reads issued by earlier CTAs.
            write_on_l2 = False
            if total_write > 0 and not stage.pin_write_onchip_sram:
                write_on_l2 = bool(
                    stage.write_buffer and total_write <= working_set.l2_effective_bytes
                )

            pending_writes = 0

            def on_all_ctas_done() -> None:
                if total_write > 0:
                    if stage.pin_write_onchip_sram:
                        if stage.write_buffer:
                            working_set.write_buffer(
                                stage.write_buffer, total_write, pin_onchip_sram=True
                            )
                    elif stage.write_buffer:
                        working_set.write_buffer(
                            stage.write_buffer, total_write, pin_onchip_sram=False
                        )
                    else:
                        working_set.advance_traffic(total_write)
                finish_stage_record()

            def on_writes_drained() -> None:
                """Close the stage once every CTA has finished and every write has landed."""
                if completed_ctas == n_ctas and pending_writes == 0:
                    on_all_ctas_done()

            def on_write_done(mem_t0: int | float, dram_write: float) -> None:
                nonlocal pending_writes
                if engine.now > mem_t0:
                    memory_intervals.append((round(mem_t0), ceil(engine.now)))
                stage_stats["dram_write_bytes"] += dram_write
                pending_writes -= 1
                on_writes_drained()

            def submit_cta_write(nbytes: int) -> None:
                """Issue one CTA's epilogue write; the stage ends with the last one."""
                nonlocal pending_writes
                pending_writes += 1
                mem_t0 = engine.now
                if write_on_l2:
                    l2_link.submit(nbytes, lambda: on_write_done(mem_t0, dram_write=0.0))
                else:
                    dram_link.submit(
                        nbytes, lambda: on_write_done(mem_t0, dram_write=float(nbytes))
                    )

            def finish_stage_record() -> None:
                end_t = ceil(engine.now)
                stage_summaries[stage.name] = StageSummary(
                    name=stage.name,
                    start=stage_start,
                    end=end_t,
                    cycles=max(1, end_t - stage_start),
                    launch_cycles=launch_dur,
                    ctas=n_ctas,
                    ctas_per_sm=occ.ctas_per_sm,
                    waves=occ.waves(n_ctas),
                    dram_read_bytes=stage_stats["dram_read_bytes"],
                    dram_write_bytes=stage_stats["dram_write_bytes"],
                    l2_hit_bytes=stage_stats["l2_hit_bytes"],
                    issued_sector_bytes=stage_stats["issued_sector_bytes"],
                    useful_bytes=stage_stats["useful_bytes"],
                    backpressure_stall_cycles=stage_stats["backpressure_stall_cycles"],
                    starvation_cycles=stage_stats["starvation_cycles"],
                )
                for child_name in children[stage.name]:
                    unmet_deps[child_name] -= 1
                    if unmet_deps[child_name] == 0:
                        run_stage(stage_map[child_name])

            def on_cta_finished(item: TileWorkItem) -> None:
                if item.write_bytes > 0 and not stage.pin_write_onchip_sram:
                    submit_cta_write(item.write_bytes)
                on_writes_drained()

            for idx, item in enumerate(items):
                launch_cta(item, cta_mem_plans[idx], on_cta_finished)

        def launch_cta(
            item: TileWorkItem,
            mem_plan: tuple[int, int, float, float, float, float],
            on_cta_finished: Callable[[TileWorkItem], None],
        ) -> None:
            def after_sm_slot() -> None:
                nonlocal completed_ctas
                sm_id = pick_sm()
                sm_active_counts[sm_id] += 1
                sm = sm_resources[sm_id]

                cta_useful, cta_issued, l2_hit, effective_l2_link_bytes, dram_read, effective_dram_link_bytes = mem_plan

                stage_stats["useful_bytes"] += cta_useful
                stage_stats["issued_sector_bytes"] += cta_issued
                stage_stats["l2_hit_bytes"] += l2_hit
                stage_stats["dram_read_bytes"] += dram_read

                n_panels = item.num_panels
                l2_splits = _split_even_float(effective_l2_link_bytes, n_panels)
                dram_splits = _split_even_float(effective_dram_link_bytes, n_panels)

                # Compute cycles per panel for each unit.
                if item.compute_cycles_override is not None:
                    override_splits = _split_even(item.compute_cycles_override, n_panels)
                    use_k64_pool = (
                        stage.use_andante_k64
                        and k64_available
                        and item.mma_precision in ("mxfp4_k64", "nvfp4_k64", "int4_k64")
                    )
                    mma_pool = sm.custom_pools.get("andante_k64") if use_k64_pool else sm.tensor_core
                    panels = [
                        {
                            "l2_read_bytes": l2_splits[p],
                            "dram_read_bytes": dram_splits[p],
                            "compute_steps": [(mma_pool, override_splits[p])],
                        }
                        for p in range(n_panels)
                    ]
                else:
                    # Compute the MMA duration once for the whole item, then
                    # split it. Rounding each panel up on its own inflates the
                    # total once the K loop is cut into many short panels.
                    mma_total = mma_cycles(
                        board, cal, item.mma_flops, item.mma_precision,
                        active_ctas=1,
                        tensor_partitions=(
                            k64_partitions
                            if (stage.use_andante_k64 and k64_available
                                and item.mma_precision in ("mxfp4_k64", "nvfp4_k64", "int4_k64"))
                            else board.tensor_partitions_per_sm
                        ),
                    ) if item.mma_flops > 0 else 0
                    mma_splits = _split_even(mma_total, n_panels)
                    sfu_splits = _split_even(item.sfu_ops, n_panels)
                    alu_splits = _split_even(item.alu_ops, n_panels)
                    sel_cands = _split_even(item.selection_candidates, n_panels)
                    idx_k = _split_even(item.index_k, n_panels)

                    use_k64_pool = (
                        stage.use_andante_k64
                        and k64_available
                        and item.mma_precision in ("mxfp4_k64", "nvfp4_k64", "int4_k64")
                    )
                    mma_pool = sm.custom_pools.get("andante_k64") if use_k64_pool else sm.tensor_core
                    mma_parts = k64_partitions if use_k64_pool else board.tensor_partitions_per_sm
                    sel_mode = (
                        "hw_streaming_radix"
                        if (stage.use_andante_selector and selector_available)
                        else item.selection_mode
                    )
                    sel_pool = (
                        sm.custom_pools.get("andante_selector")
                        if (stage.use_andante_selector and selector_available)
                        else sm.alu
                    )

                    panels = []
                    for p in range(n_panels):
                        steps: list[tuple[ResourcePool, int]] = []
                        if mma_splits[p] > 0:
                            steps.append((mma_pool, mma_splits[p]))
                        if sfu_splits[p] > 0:
                            steps.append(
                                (sfu_pool := sm.sfu, sfu_cycles(board, cal, sfu_splits[p], active_ctas=1))
                            )
                            _ = sfu_pool
                        if alu_splits[p] > 0:
                            steps.append(
                                (sm.alu, alu_cycles(board, cal, alu_splits[p], active_ctas=1))
                            )
                        if item.selection_rows > 0 and sel_cands[p] > 0:
                            steps.append(
                                (
                                    sel_pool,
                                    selection_cycles(
                                        board,
                                        cal,
                                        item.selection_rows,
                                        sel_cands[p],
                                        min(item.selection_k, sel_cands[p]),
                                        sel_mode,
                                        active_ctas=1,
                                    ),
                                )
                            )
                        if item.index_rows > 0 and (idx_k[p] > 0 or item.index_buckets > 0):
                            steps.append(
                                (
                                    sm.alu,
                                    index_transform_cycles(
                                        board,
                                        cal,
                                        item.index_rows,
                                        idx_k[p],
                                        item.index_buckets,
                                        item.index_mode,
                                        active_ctas=1,
                                    ),
                                )
                            )
                        panels.append(
                            {
                                "l2_read_bytes": l2_splits[p],
                                "dram_read_bytes": dram_splits[p],
                                "compute_steps": steps,
                            }
                        )

                pipeline = TilePipeline(
                    engine=engine,
                    name=f"{stage.name}.cta{item.item_id}",
                    panel_buffer_depth=stage.panel_buffer_depth,
                    l2_link=l2_link,
                    dram_link=dram_link,
                    compute_intervals=compute_intervals,
                    memory_intervals=memory_intervals,
                )

                def on_cta_done() -> None:
                    nonlocal completed_ctas
                    stage_stats["backpressure_stall_cycles"] += (
                        pipeline.slot_pool.wait_time + pipeline.ready_queue.producer_stall_cycles
                    )
                    stage_stats["starvation_cycles"] += pipeline.ready_queue.empty_wait_cycles
                    sm_active_counts[sm_id] -= 1
                    sm_pool.release()
                    completed_ctas += 1
                    on_cta_finished(item)

                pipeline.run(panels, on_cta_done)

            sm_pool.acquire(after_sm_slot)

        if launch_dur > 0:
            engine.schedule_after(launch_dur, on_stage_launch_done)
        else:
            on_stage_launch_done()

    for root_stage in ordered_stages:
        if unmet_deps[root_stage.name] == 0:
            run_stage(root_stage)

    complete = max(1, ceil(engine.run()))

    c_union = _interval_union(compute_intervals)
    m_union = _interval_union(memory_intervals)
    c_len = _union_length(c_union)
    m_len = _union_length(m_union)
    overlap = _intersection_length(c_union, m_union)

    def _agg_sm_util(attr: str) -> float:
        total_busy = 0.0
        for sm in sm_resources:
            pool: ResourcePool = getattr(sm, attr)
            pool._flush(max(engine.now, complete))
            total_busy += pool.busy_time
        return min(1.0, total_busy / (board.sms * complete))

    def _agg_custom_util(pool_name: str) -> float:
        total_busy = 0.0
        for sm in sm_resources:
            if pool_name in sm.custom_pools:
                pool = sm.custom_pools[pool_name]
                pool._flush(max(engine.now, complete))
                total_busy += pool.busy_time
        return min(1.0, total_busy / (board.sms * complete))

    sm_slot_util = 0.0
    if sm_slot_pools:
        denom = sum(p.capacity * complete for p in sm_slot_pools)
        if denom > 0:
            for p in sm_slot_pools:
                p._flush(max(engine.now, complete))
            sm_slot_util = min(1.0, sum(p.busy_time for p in sm_slot_pools) / denom)

    res_util = {
        "sm_slots": sm_slot_util,
        "tensor_core": _agg_sm_util("tensor_core"),
        "sfu": _agg_sm_util("sfu"),
        "alu": _agg_sm_util("alu"),
        "l2": l2_link.utilization(complete),
        "dram": dram_link.utilization(complete),
    }
    if k64_available:
        res_util["andante_k64"] = _agg_custom_util("andante_k64")
    if selector_available:
        res_util["andante_selector"] = _agg_custom_util("andante_selector")

    return SimulationSummary(
        complete_cycles=complete,
        stages=stage_summaries,
        overlap_cycles=overlap,
        compute_only_cycles=max(0, c_len - overlap),
        memory_only_cycles=max(0, m_len - overlap),
        backpressure_stall_cycles=sum(s.backpressure_stall_cycles for s in stage_summaries.values()),
        starvation_cycles=sum(s.starvation_cycles for s in stage_summaries.values()),
        dram_read_bytes=sum(s.dram_read_bytes for s in stage_summaries.values()),
        dram_write_bytes=sum(s.dram_write_bytes for s in stage_summaries.values()),
        l2_hit_bytes=sum(s.l2_hit_bytes for s in stage_summaries.values()),
        issued_sector_bytes=sum(s.issued_sector_bytes for s in stage_summaries.values()),
        useful_bytes=sum(s.useful_bytes for s in stage_summaries.values()),
        resource_utilization=res_util,
    )
