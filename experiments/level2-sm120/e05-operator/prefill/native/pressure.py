"""Native B=1 stock-SM scan and verified attention interference controls."""

import argparse
from copy import copy
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "package4"))
import capture
from dispatch import attention as verify_attention


MODELS = ("mistral", "kimi", "ernie")
LAYOUTS = ("banded", "shared", "rotated")
ARMS = ("consumer",) + tuple(p + "_" + x for x in LAYOUTS for p in ("scan", "joint"))
SHAPES = tuple((m, n) for m in MODELS for n in capture.LENGTHS
               if m != "ernie" or n != 524288)


def accounting(name, n, q):
    """Address spans in the separate E01 value and scale arrays, before caching."""
    if (name, n) not in SHAPES or q not in (128, 1024):
        raise ValueError("Unsupported pressure case")
    h = n - (128 if name == "ernie" else 0)
    ends = list(range(h - q + 4, h + 1, 4))
    return dict(scan_keys=h, group_ends=ends, scan_payload_bytes=68 * sum(ends),
                value_stride=64, scale_stride=4, group_rows=4,
                scan_logical_read_sectors=sum(2 * e + (e + 7) // 8 for e in ends),
                full_16_key_block_bytes=1088 * sum((e + 15) // 16 for e in ends),
                checksum_write_bytes=4 * q * ((h + 511) // 512),
                tiles_per_launch=8, tile_keys=512, scan_warps=8)


def make_fixture(torch, name, length, seed, operator_inputs):
    if operator_inputs:
        from operator_input import make_request
        return make_request(torch, name, length, seed)
    # The immutable prepared driver returns closures. Bind their operands once.
    index, _, attention, ids, output, maps, _, validation = capture.dsa_request(
        torch, name, length, seed)
    index_args = inspect.getclosurevars(index).nonlocals
    values = inspect.getclosurevars(attention).nonlocals
    return SimpleNamespace(ids=ids, output=output, support=maps.get("mapped", ids),
                           k=index_args["key"], ks=index_args["ks"], attention=attention,
                           c=values["c"], query=values["mq"], kv=values["kv"],
                           p={"sink": values["sink"]}, consumer=values["consumer"],
                           record={"validation": validation, "contract": "prepared"})


def consumer(fixture, name, rows):
    """Launch the last rows of the same validated full-head request."""
    support = fixture.support[-rows:]
    out = fixture.output[-rows:]
    if rows == capture.ROWS:
        return fixture.attention, support, out
    runner = copy(fixture.consumer)
    if name == "ernie":
        import dsa
        c = fixture.c
        q, kv, sink = fixture.query[-rows:], fixture.kv, fixture.p["sink"]

        def launch():
            dsa.sparse_mla_kernel[(rows, c.heads // 16)](
                q, kv, support, sink, out, c.heads, c.rope, support.size(1), c.scale,
                True, 16, 32, num_warps=4, num_stages=1)
        return launch, support, out
    runner.q, runner.ids = runner.q[-rows:], support
    if name == "mistral":
        runner.output = out
        runner.lengths = runner.lengths[-rows:]
        runner.out_lse = runner.out_lse[-rows:]
    else:
        runner.out = out
        runner.counts, runner.scratch = runner.counts[-rows:], {}
    return runner.launch, support, out


def make_scan(torch, keys, scales, rows, ctas):
    from pressure_panel import pressure_panel
    h = len(keys)
    tiles = (h + 511) // 512
    if tiles % 8 or keys.shape != (h, 16) or scales.shape != (h,):
        raise ValueError("Unexpected packed scan layout")
    # All controls access identical data. Only the address and traversal change.
    copies = keys.repeat(16, 1)
    exponents = scales.repeat(16)
    # Independent signed 64-bit prefix sums, reduced modulo 2^32 at store.
    total = keys.sum(1, dtype=torch.int64) + scales
    prefix = torch.cat((total.new_zeros(1), total.cumsum(0)))
    ends = torch.arange(h - rows + 1, h + 1, device="cuda")[:, None]
    starts = torch.arange(tiles, device="cuda") * 512
    wanted = (prefix[torch.minimum(ends, starts + 512)] -
              prefix[torch.minimum(ends, starts)]).int()
    output = torch.empty_like(wanted)

    def launch(layout):
        for first in range(0, tiles * (rows // 4), 8 * (rows // 4)):
            pressure_panel[(ctas,)](copies, exponents, output, first, h, rows,
                                    layout == "banded", 16 if layout == "rotated" else 1,
                                    num_warps=8)
    return launch, output, wanted


def capture_arm(torch, arm, scan, attention):
    # A single unmarked graph with an explicit fork and join for joint trials.
    graph = torch.cuda.CUDAGraph()
    primary, peer = torch.cuda.Stream(), torch.cuda.Stream()
    joint = arm.startswith("joint_")
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=primary):
        if joint:
            peer.wait_stream(primary)
        if arm != "consumer":
            scan(arm.split("_")[1])
        if joint:
            with torch.cuda.stream(peer):
                attention()
            primary.wait_stream(peer)
        elif arm == "consumer":
            attention()
    return graph


def symbols(torch, graph):
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        graph.replay()
        torch.cuda.synchronize()
    return [e.name for e in trace.events() if e.device_type.name == "CUDA"]


def exercise(torch, graphs, check, device, mode):
    timing = mode == "measure"
    warmups, rounds = (10, 21) if timing else (2, 2)
    names = list(graphs)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for graph in graphs.values():
        for _ in range(warmups):
            graph.replay()
    start.record()
    end.record()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    report = dict(warmups=warmups, rounds=rounds, event_check=True)
    if timing:
        report["before"] = capture.telemetry(device)
    for i in range(rounds):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            elapsed = 1000 * start.elapsed_time(end)
            if not 0 < elapsed < float("inf"):
                raise ValueError("Invalid event interval")
            samples[name].append(elapsed)
    if timing:
        report["after"] = capture.telemetry(device)
        report["graph_us"] = {k: dict(samples=v, median=statistics.median(v))
                              for k, v in samples.items()}
    check()
    return report


def run(torch, fixture, name, length, rows, args, device, hashes):
    from batch import digest
    case = accounting(name, length, rows)
    h = case["scan_keys"]
    ctas = args.ctas or device["sms"] // 2
    key = fixture.k[:h].view(torch.int32)
    scale = fixture.ks[:h].view(torch.int32).reshape(-1)
    metadata = fixture.record
    attention, support, out = consumer(fixture, name, rows)
    expected = out.clone()
    scan, checksums, wanted = make_scan(torch, key, scale, rows, ctas)
    case.update(workload=name, context=length, rows=rows, ctas=ctas, mode=args.mode,
                device=device, source_hashes=hashes, seed=20261210 + args.seed_offset,
                contract=metadata["contract"], backend=metadata["validation"]["backend"],
                validation_1024=metadata["validation"], ids_sha256=digest(fixture.ids[-rows:]),
                support_sha256=digest(support), kv_shape=list(support.shape),
                output_sha256=digest(out), key_sha256=digest(key, scale),
                checksum_sha256=digest(wanted), arms=[args.counter] if args.counter else list(ARMS))
    if args.operator_inputs:
        case.update(weights_sha256=metadata["weights_sha256"],
                    inputs_sha256=metadata["inputs_sha256"], hidden_sha256=metadata["hidden_sha256"],
                    ids_1024_sha256=metadata["ids_sha256"])
        if digest(fixture.ids) != metadata["ids_sha256"]:
            raise ValueError("Operator IDs differ from validated full suffix")
    # Distinct per four-row group and repeated head-pass demand bracket logical KV reads.
    stride, passes = {"mistral": (656, 1), "kimi": (1152, 3), "ernie": (1152, 4)}[name]
    ordered = support.reshape(rows // 4, -1).sort(1).values
    if ordered.min() < 0 or ordered.max() >= length:
        raise ValueError("Invalid physical KV slot")
    distinct = (ordered[:, 1:] != ordered[:, :-1]).sum(1) + 1
    case.update(kv_stride=stride, kv_head_passes=passes, kv_visits=support.numel(),
                kv_group_distinct=distinct.tolist(), kv_unique_group_bytes=int(distinct.sum()) * stride,
                kv_repeated_bytes=support.numel() * stride * passes,
                kv_logical_record_sectors=support.numel() * ((stride + 31) // 32),
                output_bytes=out.numel() * out.element_size())
    attention()
    for layout in LAYOUTS:
        scan(layout)
    graphs = {arm: capture_arm(torch, arm, scan, attention) for arm in case["arms"]}

    def check():
        if not torch.equal(expected, out) or not torch.equal(checksums, wanted):
            raise ValueError("Consumer or scan differs from the verified eager reference")
        if digest(support) != case["support_sha256"]:
            raise ValueError("Consumer overwrote its input")

    for arm, graph in graphs.items():
        if arm != "consumer":
            checksums.copy_(~wanted)
        if not arm.startswith("scan_"):
            out.fill_(float("nan"))
        graph.replay()
        check()
    if args.counter:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        graphs[args.counter].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        check()
    else:
        case["timing"] = exercise(torch, graphs, check, device, args.mode)
        case["consumer_kernels"] = symbols(torch, graphs["consumer"])
        verify_attention(name, case["backend"], case["consumer_kernels"],
                         prepared=not args.operator_inputs)
        check()
    if args.operator_inputs and (digest(*fixture.inputs) != metadata["inputs_sha256"]
                                 or digest(*fixture.results) != metadata["results_sha256"]):
        raise ValueError("Operator operands or outputs changed during pressure replay")
    dest = args.output / f"{name}-{length}-q{rows}"
    dest.mkdir(parents=True, exist_ok=True)
    if not args.counter and (args.mode == "measure" or args.save_addresses):
        case["support"] = capture.save_ids(dest, "support", support)
    # NCU app-range may execute the child process more than once.
    with (dest / "result.json").open("w" if args.counter else "x") as f:
        json.dump(case, f, indent=2, allow_nan=False)
        f.write("\n")
    print(name, length, rows, case["arms"], "passed", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", choices=("check", "measure"), default="check")
    cli.add_argument("--uuid")
    cli.add_argument("--workload", choices=MODELS)
    cli.add_argument("--context", type=int, choices=capture.LENGTHS)
    cli.add_argument("--rows", type=int, choices=(128, 1024))
    cli.add_argument("--ctas", type=int)
    cli.add_argument("--seed-offset", "--offset", type=int, default=0)
    cli.add_argument("--operator-inputs", action="store_true", help="Use benchmark request zero")
    cli.add_argument("--save-addresses", action="store_true")
    cli.add_argument("--counter", choices=ARMS, help="One warmed graph in an NCU app range")
    args = cli.parse_args()
    cases = [(m, n) for m, n in SHAPES if args.workload in (None, m) and args.context in (None, n)]
    if (not __debug__ or not cases or not 0 <= args.seed_offset < 2**31
            or args.ctas is not None and args.ctas < 1):
        cli.error("Invalid configuration")
    if args.counter and (len(cases) != 1 or not args.rows):
        cli.error("Specify exactly one workload, context and row count for NCU")
    if args.mode == "check" and args.seed_offset in (200000, 300000, 400000):
        cli.error("Confirmation offsets are reserved")
    hashes = capture.sources()
    for path in (Path(__file__), HERE / "pressure_panel.py", HERE / "dispatch.py"):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.operator_inputs:
        path = HERE / "operator_input.py"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one physical board")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode(args.mode, p.name, (p.major, p.minor), p.multi_processor_count,
                       str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    from reference import metadata
    device = metadata()
    device["flashinfer"] = capture.version("flashinfer-python")
    for name, length in cases:
        request = make_fixture(torch, name, length, 20261210 + args.seed_offset, args.operator_inputs)
        for rows in ([args.rows] if args.rows else [1024, 128]):
            run(torch, request, name, length, rows, args, device, hashes)
        del request


if __name__ == "__main__":
    main()
