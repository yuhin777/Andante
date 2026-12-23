"""Measure a finite causal suffix and a closed loop of B private requests.

This driver only consumes the immutable package4 assembled by the staging script.
The 5080 check executes CUDA timing and ordering, without exporting a timing target.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import dispatch as kernels
from operator_input import LENGTHS, make_request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "package4"))

ARMS = ("serial", "pipeline")
# Paired repetitions, warm completion epochs, short and long observation windows.
PROTOCOL = {"check": (2, 1, 1, 2), "pilot": (5, 2, 4, 8), "confirm": (21, 2, 8, 32)}
HOLDOUT = (200000, 300000, 400000)
EXTRA = {"ax": 262144, "dots_bf": 524288}
COUNTS = (1, 2, 4, 8, 16, 32)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def check_args(args):
    if not __debug__:
        raise ValueError("Functional checks require Python assertions")
    if tuple(sorted(set(args.counts))) != tuple(args.counts):
        raise ValueError("B must be strictly increasing")
    if (args.tier == "confirm") != (args.offset in HOLDOUT):
        raise ValueError("Only confirmation can use the three reserved offsets")
    if args.tier != "check" and not args.uuid:
        raise ValueError("A physical target UUID is required")
    if args.offset not in (0, 100000, *HOLDOUT) and not (
            args.tier == "check" and args.offset in (110000, 120000)):
        raise ValueError("Use a declared seed range")


def order(i):
    return ARMS if i % 2 == 0 else ARMS[::-1]


def interval(start, end):
    us = 1000.0 * start.elapsed_time(end)
    if not math.isfinite(us) or us <= 0:
        raise ValueError("Nonpositive or nonfinite GPU window")
    return us


class Request:
    def __init__(self, torch, name, length, seed, first, trace):
        import capture
        from batch import digest

        collector = None
        if first and trace:
            from selector_trace import Collector
            collector = Collector(length)
        self.op = op = make_request(torch, name, length, seed, collector=collector)
        if collector is not None:
            self.trace, self.stops = collector.finish()
        self.record = dict(op.record)
        if name == "csa":
            self.record["validation"]["backend"] = kernels.BACKENDS["csa"]
        if self.record["seed"] != seed or len(op.results[0]) != capture.ROWS:
            raise ValueError("Fixture identity or suffix mismatch")
        self.reference = digest(*op.results)
        self.input_verified = False
        self.record.update(checked_sha256=self.reference, ids_sha256=digest(op.results[0]))
        pointers = [x.data_ptr() for x in op.inputs + op.results]
        stages = [op.prepare, op.index, op.mapping, op.attention]
        self.serial, _ = capture.graph_for(torch, stages, False, False)
        self.producer, _ = capture.graph_for(torch, stages[:2], False, False)
        self.consumer, _ = capture.graph_for(torch, stages[2:], False, False)
        if first:
            self.finite, self.markers = capture.graph_for(torch, stages[:2], True, True)
            self.full, self.stages = capture.graph_for(torch, stages, True, True)
        if [x.data_ptr() for x in op.inputs + op.results] != pointers:
            raise ValueError("Preparation must use the same storage in every graph")
        self.ready = torch.cuda.Event()

    def verify(self, prepared=False):
        from batch import digest
        if digest(*self.op.results) != self.reference:
            raise ValueError(f"Output or ID mismatch at seed {self.record['seed']}")
        if prepared and digest(*self.op.inputs) != self.record["inputs_sha256"]:
            raise ValueError(f"Prepared input mismatch at seed {self.record['seed']}")
        self.input_verified |= prepared


def enqueue(cuda, pool, count, side, releases, stop, taps, marked=False):
    """FIFO completion order means ticket i releases slot i % B before i+B.

    Ticket i uses pool[i % P] with P>B in the steady loop. Its previous
    use was earlier than i-B, hence is also retired when that slot opens.
    Timing taps live on the completion stream, before the reader release.
    """
    stream = cuda.current_stream()
    end_stream = stream if side is None else side
    for i in range(stop):
        slot = i % count
        r = pool[i % len(pool)]
        if i >= count and side is not None:
            stream.wait_event(releases[slot])
        if side is None:
            (r.full if i == 0 and marked else r.serial).replay()
        else:
            (r.finite if i == 0 and marked else r.producer).replay()
            r.ready.record(stream)
            with cuda.stream(side):
                side.wait_event(r.ready)
                r.consumer.replay()
        if i + 1 in taps:
            taps[i + 1].record(end_stream)
        if side is not None:
            releases[slot].record(side)
    if side is not None:
        stream.wait_stream(side)


def run_case(torch, pool, b, tier, device, steady):
    import capture
    cuda = torch.cuda
    reps, warm, short, long = PROTOCOL[tier]
    streams = {"serial": None, "pipeline": cuda.Stream()}
    releases = [cuda.Event() for _ in range(b)]
    first = pool[0]
    cases = pool[:b]
    # Allocate events outside the timed work and force stream initialization.
    clocks = [cuda.Event(enable_timing=True) for _ in range(5)]
    for event in clocks + releases:
        event.record()
    cuda.synchronize()

    def submit(side, requests, stop, taps=None, marked=False):
        enqueue(cuda, requests, b, side, releases, stop, taps or {}, marked)

    for side in streams.values():
        for marked in (True, False):
            for r in cases:
                r.op.poison()
            submit(side, cases, b, marked=marked)
            cuda.synchronize()
            for r in cases:
                r.verify(prepared=(r is first and b == 1) or not r.input_verified)
        if steady:
            for r in pool:
                r.op.poison()
            submit(side, pool, len(pool) + b)
            cuda.synchronize()
            for r in pool:
                r.verify(prepared=not r.input_verified)
        for _ in range(1 if tier == "check" else 10):
            submit(side, cases, b)
        cuda.synchronize()

    result = dict(batch=b, pool=len(pool), finite_rows=b * 1024, steady=steady,
                  warm_epochs=warm, windows=[short, long], pairs=reps,
                  rows_per_window=[b * short * 1024, b * long * 1024] if steady else [],
                  rows_after_window=b * 1024 if steady else 0, before=capture.telemetry(device),
                  samples=[])
    timing_begin = time.monotonic()
    for sample in range(reps):
        for arm in order(sample):
            side = streams[arm]
            start, finish, left, mid, right = clocks
            # Both boundaries are recorded in the same marked execution.
            submit(side, cases, b, {b: finish}, True)
            finish.synchronize()
            events = first.stages if side is None else first.markers
            t1, t2 = interval(events[0], events[1]), interval(events[0], finish)
            sparse = interval(events[1], finish)
            if abs(t2 - (t1 + sparse)) > max(.5, 1e-5 * t2):
                raise ValueError("Non-additive same-run timestamps")
            row = dict(pair=sample, arm=arm, t0_us=0, first_qk_us=t1, final_us=t2,
                       index_to_output_us=sparse)
            if b == 1 and side is None:
                row.update(index_us=interval(events[1], events[2]),
                           map_attention_us=interval(events[2], events[-1]))
            start.record()
            submit(side, cases, b, {b: finish})
            finish.synchronize()
            row["unmarked_us"] = interval(start, finish)
            if steady:
                # An extra epoch after the right endpoint avoids deliberate drain.
                taps = {warm*b: left, (warm+short)*b: mid, (warm+long)*b: right}
                submit(side, pool, (warm + long + 1) * b, taps)
                cuda.synchronize()
                row["window_us"] = [interval(left, mid), interval(left, right)]
            if tier != "check":
                result["samples"].append(row)
    cuda.synchronize()
    result["timing_loop_wall_s"] = time.monotonic() - timing_begin
    result["after"] = capture.telemetry(device)
    for r in pool:
        r.verify()
    result["verified"] = True
    return result


def conversion_control(torch, op, tier):
    """Additional layout work for a contiguous proposed path, outside native time."""
    import capture
    from convert import conversion

    write, verify, info = conversion(torch, op)
    write()
    verify()
    graph, _ = capture.graph_for(torch, [write], False, False)
    write.poison()
    graph.replay()
    torch.cuda.synchronize()
    verify()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(10):
        graph.replay()
    samples = []
    for _ in range(PROTOCOL[tier][0]):
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(interval(a, b))
    verify()
    return dict(**info, verified=True, samples_us=[] if tier == "check" else samples)


def dispatch(torch, r):
    """Record actual kernel symbols in a separate replay, never in timing."""
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            r.serial.replay()
            torch.cuda.synchronize()
        names = [e.name for e in prof.events() if str(e.device_type).endswith("CUDA")]
    except (RuntimeError, AssertionError) as err:
        torch.cuda.synchronize()
        return dict(status="unavailable", reason=str(err))
    r.verify()
    return dict(status="recorded" if names else "unavailable", kernels=names)


def sweep(torch, args, name, length, directory, device, sources):
    import capture
    trace = args.selector_trace or name in EXTRA or length == 1048576
    if trace:
        sources = sources.copy()
        for filename in ("selector_trace.py", "selector_trace.cpp"):
            sources[filename] = sha(ROOT / filename)
    cuda = torch.cuda
    gc.collect()
    cuda.empty_cache()
    start = time.monotonic()
    pool, runs = [], []
    peak = resident = 0
    record = dict(schema="sm120.operator.v1", tier=args.tier, workload=name, context=length,
                  seed_offset=args.offset, source_hashes=sources, device=device, rows=1024,
                  request_pool="cyclic_private_prefixes", requests=[], cases=runs,
                  counts=args.counts, spare=args.spare)
    for b in args.counts:
        needed = b + (b if args.spare == "double" else 1)
        while len(pool) < needed:
            cuda.empty_cache()
            free, total = cuda.mem_get_info()
            # First obtain as many slots as needed for finite work, then one
            # extra resident prefix for a closed-loop replacement.
            target = b if len(pool) < b else needed
            required = peak + (target - len(pool) - 1) * resident + total // 10
            if free < required:
                record["capacity_stop"] = dict(batch=b, pool_size=len(pool), required=required,
                                                free=free, reserve=total // 10)
                break
            before = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            stamp = time.monotonic()
            seed = (713 if name == "csa" else 20261210) + args.offset + 97 * len(pool)
            req = Request(torch, name, length, seed, not pool, trace)
            cuda.synchronize()
            req.record["setup_wall_s"] = time.monotonic() - stamp
            peak = max(peak, cuda.max_memory_allocated() - before)
            resident = max(resident, cuda.memory_allocated() - before)
            if pool and any(req.record[k] != pool[0].record[k] for k in ("contract", "weights_sha256")):
                raise ValueError("Shared layer identity changed across slots")
            if any(req.record[k] == old.record[k] for k in ("inputs_sha256", "ids_sha256") for old in pool):
                raise ValueError("Private requests unexpectedly share inputs or IDs")
            pool.append(req)
            record["requests"].append(req.record)
            if len(pool) == 1:
                if trace:
                    record.update(trace=req.trace, stops=req.stops, geometry=req.op.geometry,
                                  main_kv=str(req.op.kv.dtype))
                record["ids"] = capture.save_ids(directory, "first", req.op.results[0])
        if len(pool) >= b:
            steady = len(pool) == needed
            stamp = time.monotonic()
            row = run_case(torch, pool if steady else pool[:b], b, args.tier, device, steady)
            row.update(allocated_bytes=cuda.memory_allocated(), wall_s=time.monotonic() - stamp)
            print(name, length, b, "steady" if steady else "finite only", flush=True)
            runs.append(row)
            save(directory / f"b{b}.json", row)
        if "capacity_stop" in record:
            break
    if pool:
        record["conversion"] = conversion_control(torch, pool[0].op, args.tier)
        record["dispatch"] = dispatch(torch, pool[0])
        kernels.dispatch(record)
    record.update(wall_s=time.monotonic() - start, resident_increment=resident, peak_increment=peak)
    save(directory / "run.json", record)
    if not runs:
        raise RuntimeError("No requested finite batch fits")


def main():
    import capture
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--tier", choices=PROTOCOL, default="check")
    cli.add_argument("--uuid")
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--workload", nargs="+", choices=(*capture.PROFILES, *EXTRA),
                     default=capture.PROFILES)
    cli.add_argument("--context", nargs="+", choices=LENGTHS, type=int, default=capture.LENGTHS)
    cli.add_argument("--selector-trace", action="store_true",
                     help="Also collect request-zero selector events for the original 15 shapes")
    cli.add_argument("--counts", nargs="+", choices=COUNTS, type=int, default=[1, 2])
    cli.add_argument("--spare", choices=("one", "double"), default="one")
    args = cli.parse_args()
    check_args(args)
    sources = capture.sources()
    for name in ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py"):
        sources[name] = sha(ROOT / name)
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one physical GPU")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("check" if args.tier == "check" else "measure",
                       p.name, (p.major, p.minor), p.multi_processor_count, str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    from reference import metadata
    device = metadata()
    device["flashinfer"] = capture.version("flashinfer-python")
    for n in args.context:
        for name in args.workload:
            dest = args.output / str(n) / name
            dest.mkdir(parents=True, exist_ok=False)
            sweep(torch, args, name, n, dest, device, sources)


if __name__ == "__main__":
    main()
