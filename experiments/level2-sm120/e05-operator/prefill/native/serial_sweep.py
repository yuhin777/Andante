"""Measure one prepared Native Serial workload, increasing private prefixes in a fresh directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter


PROFILES = ("csa", "glm", "ernie", "kimi", "mistral", "ax", "dots_bf")
LENGTHS = (131072, 262144, 524288, 1048576)
OFFSETS = (200000, 300000, 400000)
SIZES = tuple(range(1, 17))
BUNDLES = (
    "4a9914e53c97c4245018bfa5dba0a9873ea232c2dc7955563e035d5ccf5c19c0",
    "9ee3d14566be5f5c7b8b86696d3586a0ebf8535a7aa4eafc9c9ee094f0c2db4d",
)


def plan(batches, skip):
    if (not set(batches) <= set(SIZES) or not set(skip) <= set(SIZES)
            or len(set(batches)) != len(batches) or len(set(skip)) != len(skip)):
        raise ValueError("Use distinct batch sizes from 1 through 16")
    counts = sorted(set(batches) - set(skip))
    if not counts:
        raise ValueError("No batch selected")
    return counts


def memory(cuda):
    free, total = cuda.mem_get_info()
    return dict(allocated_bytes=cuda.memory_allocated(), reserved_bytes=cuda.memory_reserved(),
                peak_bytes=cuda.max_memory_allocated(), peak_reserved_bytes=cuda.max_memory_reserved(),
                free_bytes=free, total_bytes=total)


def request_type(prepared, capture):
    class SerialRequest(prepared.Request):
        """Keep the frozen oracle and output poisoning, capturing only the timed graph."""
        def __init__(self, torch, name, length, seed, defer_capture=False):
            self.op = op = prepared.make_request(torch, name, length, seed)
            self.record = dict(op.record, checked_sha256=op.record["results_sha256"])
            if name == "csa":
                self.record["validation"]["backend"] = prepared.benchmark.kernels.BACKENDS["csa"]
            if self.record["seed"] != seed or len(op.results[0]) != capture.ROWS:
                raise ValueError("Invalid private request")
            if not defer_capture:
                self.capture_serial(torch)

        def capture_serial(self, torch):
            op = self.op
            self.serial, _ = capture.graph_for(torch, [op.index, op.mapping, op.attention], False, False)

    return SerialRequest


def validate(records, new):
    if records and any(new[k] != records[0][k] for k in ("contract", "weights_sha256")):
        raise ValueError("Inconsistent layer")
    if any(new[k] == old[k] for old in records for k in ("seed", "inputs_sha256", "ids_sha256")):
        raise ValueError("Duplicate private request")


class InputMismatch(ValueError):
    """A changed input invalidates every pending interval in the group."""


class OutputMismatch(ValueError):
    """An output mismatch with intact inputs is a hard correctness failure."""


class Verifier:
    def __init__(self, cuda, digest, workers, each):
        self.cuda, self.digest, self.workers, self.each = cuda, digest, workers, each
        self.input_s = self.output_s = 0.

    @property
    def seconds(self):
        return self.input_s + self.output_s

    def check(self, pool, inputs):
        """Drain GPU work first. Workers read private tensors and any shared immutable parameters."""
        def one(req):
            with self.cuda.device(0):
                tensors = req.op.inputs if inputs else req.op.results
                expected = req.record["inputs_sha256" if inputs else "checked_sha256"]
                return self.digest(*tensors) == expected

        self.cuda.synchronize()
        start = perf_counter()
        if self.workers == 1 or len(pool) == 1:
            matched = list(map(one, pool))
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                matched = list(executor.map(one, pool))
        self.cuda.synchronize()
        if inputs:
            self.input_s += perf_counter() - start
        else:
            self.output_s += perf_counter() - start
        if not all(matched):
            seed = pool[matched.index(False)].record["seed"]
            if inputs:
                raise InputMismatch(f"Changed prepared input for seed {seed}")
            # Detect an input fault even when an output fails before the group drain.
            self.check(pool, True)
            raise OutputMismatch(f"Changed ID, mapping, output or LSE for seed {seed}")

    def point(self, pool):
        if self.each:
            self.check(pool, True)
        self.check(pool, False)


def measure(cuda, prepared, capture, pool, device, progress, verifier):
    n = len(pool)
    started, checked = perf_counter(), verifier.seconds
    progress.update(phase="precheck", request=None)
    cuda.reset_peak_memory_stats()
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    cuda.synchronize()
    for req in pool:
        req.clear_outputs()
    prepared.submit(cuda, pool, None)
    verifier.point(pool)
    progress["phase"] = "warmup"
    for _ in range(10):
        prepared.submit(cuda, pool, None)
    cuda.synchronize()
    repeats = prepared.benchmark.PROTOCOL["confirm"][0]
    if repeats != 21:
        raise ValueError("Unexpected confirmation protocol")
    before = capture.telemetry(device)
    progress["phase"] = "measure"
    samples = []
    for pair in range(repeats):
        start.record()
        prepared.submit(cuda, pool, None)
        end.record()
        end.synchronize()
        samples.append(dict(pair=pair, arm="serial", unmarked_us=prepared.benchmark.interval(start, end)))
    after = capture.telemetry(device)
    progress["phase"] = "postcheck"
    verifier.point(pool)
    stats = memory(cuda)
    return dict(batch=n, rows=1024*n, finite_rows=1024*n, arms=["serial"], warmups=10,
                pairs=repeats, samples=samples, before=before, after=after,
                verified=True, inputs_verified=False, memory=stats, peak_bytes=stats["peak_bytes"],
                elapsed_s=perf_counter()-started, verification_s=verifier.seconds-checked,
                verify_each=verifier.each,
                serial_us=median(s["unmarked_us"] for s in samples))


def is_oom(cuda, exc):
    return isinstance(exc, cuda.OutOfMemoryError) or any(x in str(exc).lower() for x in (
        "cuda out of memory", "cuda error: out of memory", "cudaerrormemoryallocation"))


def oom(cuda, exc, progress, resident):
    cause = exc
    # Ending an invalidated capture can raise a second exception over the allocation error.
    while not is_oom(cuda, cause):
        cause = cause.__cause__ or cause.__context__
        if progress.get("phase") != "capture" or cause is None:
            raise exc
    failure = dict(**progress, resident_requests=resident, error=type(cause).__name__, message=str(cause))
    if cause is not exc:
        failure["capture_error"] = str(exc)
    try:
        failure["memory"] = memory(cuda)
    except RuntimeError as secondary:
        failure["memory_error"] = str(secondary)
    print("CUDA OOM", failure, flush=True)
    return failure


def group(torch, prepared, capture, args, device, verifier, directory):
    cuda = torch.cuda
    save = prepared.benchmark.save
    request = request_type(prepared, capture)
    base = (713 if args.workload == "csa" else 20261210) + args.offset
    pool, records, stats, cases = [], [], [], []
    captures = []
    directory.mkdir()
    failure = None
    started = perf_counter()
    for i in range(args.pool_size):
        print(f"Preparing request {i} of {args.pool_size}", flush=True)
        cuda.reset_peak_memory_stats()
        prior = cuda.memory_allocated()
        try:
            req = request(torch, args.workload, args.context, base + 97*i, args.defer_capture)
            cuda.synchronize()
        except RuntimeError as exc:
            failure = oom(cuda, exc, dict(phase="prepare", request=i, batch=i+1), i)
            save(directory / "oom.json", failure)
            break
        validate(records, req.record)
        pool.append(req)
        records.append(req.record)
        info = memory(cuda)
        info.update(request=i, seed=base + 97*i, added_bytes=info["allocated_bytes"]-prior,
                    input_bytes=sum(t.nbytes for t in req.op.inputs),
                    result_bytes=sum(t.nbytes for t in req.op.results))
        stats.append(info)
        save(directory / f"request{i}.json", dict(record=req.record, memory=info))
        print(f"Resident {len(pool)} requests", info, flush=True)
        del req
    if args.defer_capture and not failure:
        # Every private request stays resident. Each graph still gets its own allocator pool.
        for i, req in enumerate(pool):
            cuda.reset_peak_memory_stats()
            prior = cuda.memory_allocated()
            try:
                req.capture_serial(torch)
                cuda.synchronize()
            except RuntimeError as exc:
                failure = oom(cuda, exc, dict(phase="capture", request=i, batch=len(pool)), len(pool))
                save(directory / "oom.json", failure)
                break
            info = memory(cuda)
            info.update(request=i, seed=req.record["seed"], added_bytes=info["allocated_bytes"]-prior)
            captures.append(info)
            save(directory / f"capture{i}.json", info)
            print(f"Captured {i+1} graphs", info, flush=True)
    elif failure and not args.defer_capture:
        # Release the failed constructor's traceback and scratch before timing any smaller prefixes.
        gc.collect()
        cuda.empty_cache()
    build_s = perf_counter() - started
    # Retry a failed deferred build in a fresh process with a smaller resident pool.
    if pool and (not args.defer_capture or not failure):
        if not verifier.each:
            verifier.check(pool, True)
        for b in args.counts:
            if b > len(pool):
                break
            progress = dict(batch=b)
            try:
                case = measure(cuda, prepared, capture, pool[:b], device, progress, verifier)
            except RuntimeError as exc:
                other = oom(cuda, exc, progress, len(pool))
                save(directory / f"oom-b{b}.json", other)
                if failure:
                    other["prepare_oom"] = failure
                failure = other
                break
            save(directory / f"b{b}.json", case)
            cases.append(case)
            print(f"Pending acceptance B={b} Native Serial {case['serial_us']:.3f} us", flush=True)
        if not verifier.each:
            verifier.check(pool, True)
    completed = [case["batch"] for case in cases]
    not_run = [b for b in args.counts if b not in completed and b != (failure or {}).get("batch")]
    result = dict(completed=completed, requests=records, memory=stats, cases=cases,
                  status="oom" if failure else "ok", oom=failure, not_run=not_run, build_s=build_s)
    if args.defer_capture:
        result["captures"] = captures
    return result


def acquire(torch, prepared, capture, args, device, manifest, digest):
    started = perf_counter()
    save = prepared.benchmark.save
    run = dict(schema="sm120.native_serial.v1", tier="confirm", boundary="prepared_sparse",
               workload=args.workload, context=args.context, seed_offset=args.offset, rows=1024,
               bundle=manifest, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               device=device, counts=args.counts, pool_size=args.pool_size, workers=args.workers,
               verify_each=args.verify_each, fallback=False)
    if args.defer_capture:
        run["defer_capture"] = True
    args.out.mkdir(parents=True)
    save(args.out / "start.json", run)
    verifier = Verifier(torch.cuda, digest, args.workers, args.verify_each)
    try:
        result = group(torch, prepared, capture, args, device, verifier, args.out / "group")
    except (InputMismatch, OutputMismatch) as exc:
        save(args.out / "group/rejected.json", dict(reason=str(exc), elapsed_s=perf_counter()-started,
                                                   verification_s=verifier.seconds))
        if args.verify_each or isinstance(exc, OutputMismatch):
            raise
        run.update(fallback=True, verify_each=True)
    if run["fallback"]:
        print("Rejected group. Rebuilding requests for per-prefix input checks.", flush=True)
        import operator_input
        operator_input._parameters.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        verifier = Verifier(torch.cuda, digest, args.workers, True)
        result = group(torch, prepared, capture, args, device, verifier, args.out / "fallback")
    if prepared.suite.validate(args.bundle) != manifest:
        raise ValueError("Capture bundle changed during the run")
    for i, (record, info) in enumerate(zip(result["requests"], result["memory"], strict=True)):
        save(args.out / f"request{i}.json", dict(record=record, memory=info))
    for i, info in enumerate(result.get("captures", [])):
        save(args.out / f"capture{i}.json", info)
    for case in result["cases"]:
        case["inputs_verified"] = True
        save(args.out / f"b{case['batch']}.json", case)
    if result["oom"]:
        save(args.out / "oom.json", result["oom"])
    run.update(result, inputs_verified=bool(result["completed"]), verification_s=verifier.seconds,
               input_check_s=verifier.input_s, output_check_s=verifier.output_s, elapsed_s=perf_counter()-started)
    save(args.out / "run.json", run)
    print("Final", run["status"], run["completed"], "elapsed_s", run["elapsed_s"],
          "verification_s", run["verification_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Frozen prepared or four-arm bundle")
    parser.add_argument("out", type=Path, help="Fresh directory for exactly one workload, length and offset")
    parser.add_argument("--workload", choices=PROFILES, required=True)
    parser.add_argument("--context", choices=LENGTHS, type=int, required=True)
    parser.add_argument("--offset", choices=OFFSETS, type=int, required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=SIZES)
    parser.add_argument("--skip", type=int, nargs="+", default=())
    parser.add_argument("--pool-size", type=int, choices=SIZES, help="Resident requests, default max selected B")
    parser.add_argument("--defer-capture", action="store_true",
                        help="Prepare all private requests before capturing their independent graphs")
    parser.add_argument("--verify-each", action="store_true", help="Check inputs per prefix instead of per group")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4, help="Read-only digest workers")
    args = parser.parse_args()
    args.counts = plan(args.batches, args.skip)
    args.pool_size = args.pool_size or max(args.counts)
    if args.pool_size < max(args.counts):
        parser.error("Pool must cover every selected prefix")
    args.bundle = args.bundle.resolve()
    if not __debug__ or args.out.resolve().is_relative_to(args.bundle):
        raise ValueError("Enable assertions and keep output outside the capture bundle")
    manifest = sha256((args.bundle / "manifest.json").read_bytes()).hexdigest()
    if manifest not in BUNDLES:
        raise ValueError("Expected an unmodified prepared capture bundle")
    sys.path.insert(0, str(args.bundle))
    import suite
    if suite.validate(args.bundle) != manifest:
        raise ValueError("Wrong prepared manifest")
    import prepared
    import capture
    import torch
    from batch import digest
    from reference import metadata
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose a single RTX 5090")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure", p.name, (p.major, p.minor), p.multi_processor_count, str(p.uuid), args.uuid)
    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    acquire(torch, prepared, capture, args, device, manifest, digest)


if __name__ == "__main__":
    main()
