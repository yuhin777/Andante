"""Audit direct preparation and compare CUDA graphs on one private request."""

import argparse
import json
import math
from pathlib import Path
import shutil
from statistics import median
import sys

import benchmark
from convert import conversion
from direct_layout import DirectPreparation, PROFILES, canonical
from operator_input import LENGTHS, make_request
import suite

ROOT = Path(__file__).resolve().parent
FILES = ("direct_prepare.py", "direct_layout.py", "direct_pack.py")
ARMS = ("native", "adapted", "matched_split", "direct", "adapter", "native_main", "direct_main")


def stage(source, destination, reuse=False):
    if reuse:
        suite.validate(source)
        if destination.resolve().is_relative_to(source.resolve()):
            raise ValueError("Keep the frozen source bundle intact")
        shutil.copytree(source, destination)
    else:
        suite.bundle(source, destination)
    for name in FILES:
        shutil.copy2(ROOT / name, destination / name)
    (destination / "manifest.json").write_text(json.dumps(suite.inventory(destination), indent=2) + "\n")
    print(suite.validate(destination))


def summary(samples):
    if len(samples) != 21 or any(set(x) != set(ARMS) or any(
            not math.isfinite(t) or t <= 0 for t in x.values()) for x in samples):
        raise ValueError("Expected 21 complete rounds of positive GPU times")
    medians = {k: median(x[k] for x in samples) for k in ARMS}

    def delta(left, right):
        return median(x[left] - x[right] for x in samples)

    return dict(median_us=medians, paired_delta_us=dict(
        direct_minus_native=delta("direct", "native"),
        direct_minus_matched_split=delta("direct", "matched_split"),
        adapted_minus_direct=delta("adapted", "direct"),
        adapted_minus_native=delta("adapted", "native"),
        main_after_direct_minus_native=delta("direct_main", "native_main")))


def verify_direct(torch, d, graph, expected):
    """Poison both layouts, then read the canonical result through the native oracle."""
    from batch import digest

    op = d.op
    q, qs, k, ks, w = op.inputs[:5]
    n = d.info["appended_keys"]
    op.poison()
    d.query.fill_(255)
    d.tail.fill_(255)
    graph.replay()
    if any(not (x == 255).all() for x in (q, qs, k[-n:], ks[-n:])) or not w.isnan().all():
        raise ValueError("Direct path wrote a second split index layout")
    if raw(torch, d.query) != expected[0] or raw(torch, d.tail) != expected[1]:
        raise ValueError("Direct query, scale, weight or key bytes changed")

    # FlashInfer needs split buffers. This diagnostic decodes every byte of the
    # actual blocked operand, including the prefix, before re-running selection.
    q.copy_(d.query[:, :1024].reshape_as(q))
    qs.copy_(d.query[:, 1024:1088].reshape_as(qs))
    w.copy_(d.query[:, 1088:].view(torch.float32).reshape_as(w))
    k.copy_(d.keys[:, :1024].reshape_as(k))
    ks.copy_(d.keys[:, 1024:].reshape_as(ks))
    if digest(*op.inputs) != op.record["inputs_sha256"]:
        raise ValueError("Direct preparation changed the prefix, query, weights or cache")
    if d.csa:
        scores = torch.empty_like(op.ids, dtype=torch.float32)
        op.case.select(op.weights, scores)
    else:
        _, scores = op.index(True)
    if digest(scores) != op.record["validation"]["selected_score_bits_sha256"]:
        raise ValueError("Changed selected score bits")
    op.mapping()
    op.attention()
    if digest(*op.results) != op.record["results_sha256"]:
        raise ValueError("Changed IDs, mapped slots, native attention output or LSE")


def raw(torch, tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def timed(torch, graphs, device):
    import capture

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    before = capture.telemetry(device)
    for _ in range(10):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    samples = []
    for i in range(21):
        row = {}
        # Rotate the first launch. Each of seven arms occupies each position
        # three times. The two Main probes replay exactly the same graph.
        j = i % len(ARMS)
        for arm in ARMS[j:] + ARMS[:j]:
            key = arm
            if arm.endswith("_main"):
                graphs[arm.removesuffix("_main")].replay()
                key = "main"
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            row[arm] = benchmark.interval(start, end)
        samples.append(row)
    return dict(before=before, after=capture.telemetry(device), samples_us=samples, **summary(samples))


def measure(torch, name, length, offset, confirm, device):
    import capture
    from batch import digest

    seed = (713 if name == "csa" else 20261210) + offset
    op = make_request(torch, name, length, seed)
    d = DirectPreparation(op)
    n = d.info["appended_keys"]
    q, qs, k, ks, w = op.inputs[:5]
    expected = (canonical(raw(torch, q), raw(torch, qs), raw(torch, w)),
                canonical(raw(torch, k[-n:]), raw(torch, ks[-n:])))
    copy, check_copy, info = conversion(torch, op)
    if (info["query_bytes"] != d.info["query_bytes"] or info["append_bytes"] != d.info["append_bytes"]
            or info["logical_read_bytes"] != d.info["adapter_read_bytes"]
            or info["logical_write_bytes"] != d.info["adapter_write_bytes"]):
        raise ValueError("Mismatched historical adapter coverage")

    steps = dict(native=[op.prepare], adapted=[op.prepare, copy], matched_split=[d.prepare_split],
                 direct=[d.prepare], adapter=[copy], main=[op.mapping, op.attention])
    graphs = {}
    for key, stages in steps.items():
        for fn in stages:
            fn()
        graphs[key], _ = capture.graph_for(torch, stages, False, False)
    for key in ("native", "adapted", "matched_split"):
        op.poison()
        copy.poison()
        graphs[key].replay()
        if digest(*op.inputs) != op.record["inputs_sha256"]:
            raise ValueError(f"Unexpected {key} preparation digest")
        if key == "adapted":
            check_copy()
    copy.poison()
    graphs["adapter"].replay()
    check_copy()
    verify_direct(torch, d, graphs["direct"], expected)
    for x in op.results[1:]:
        x.fill_(float("nan") if x.is_floating_point() else -2)
    graphs["main"].replay()
    if digest(*op.results) != op.record["results_sha256"]:
        raise ValueError("Native Main graph changed the verified consumer output")
    timing = timed(torch, graphs, device) if confirm else {}
    if digest(*op.inputs) != op.record["inputs_sha256"] or digest(*op.results) != op.record["results_sha256"]:
        raise ValueError("Input or consumer changed during replay")
    check_copy()
    verify_direct(torch, d, graphs["direct"], expected)
    return dict(request=op.record, layout=d.info, query_sha256=digest(d.query),
                keys_sha256=digest(d.keys), append_sha256=digest(d.tail),
                adapter=info, verified=True, timing=timing)


def run(args):
    if not __debug__ or sys.byteorder != "little" or args.output.resolve().is_relative_to(ROOT):
        raise ValueError("Use assertions on a little-endian host and a separate output directory")
    confirm = args.tier == "confirm"
    if args.offset is None:
        args.offset = 200000 if confirm else 100000
    args.counts = [1]
    benchmark.check_args(args)
    manifest = suite.validate(ROOT)
    sources = json.loads((ROOT / "manifest.json").read_text())
    if not set(FILES) <= sources.keys():
        raise ValueError("Stage the direct preparation benchmark first")
    import capture
    import torch
    import triton
    from reference import metadata

    capture.sources()
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure" if confirm else "check", p.name, (p.major, p.minor),
                       p.multi_processor_count, str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"), triton=triton.__version__)
    for length in args.context:
        for name in args.workload:
            out = args.output / str(args.offset) / str(length) / name
            out.mkdir(parents=True, exist_ok=False)
            print("Direct preparation", name, length, flush=True)
            record = measure(torch, name, length, args.offset, confirm, device)
            if suite.validate(ROOT) != manifest:
                raise ValueError("Bundle changed during the check")
            record.update(schema="sm120.direct-preparation.v1", batch=1, tier=args.tier, device=device,
                          seed_offset=args.offset, manifest_sha256=manifest, source_hashes=sources)
            benchmark.save(out / "run.json", record)
            print("Verified", name, length, record["timing"].get("median_us"), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    for cmd in ("stage", "extend"):
        parser = sub.add_parser(cmd)
        parser.add_argument("source", type=Path, help="Pinned SGLang source or frozen bundle for extend")
        parser.add_argument("destination", type=Path)
    parser = sub.add_parser("run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", choices=PROFILES, nargs="+", default=tuple(PROFILES))
    parser.add_argument("--context", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    parser.add_argument("--offset", type=int)
    parser.add_argument("--tier", choices=("check", "confirm"), default="check")
    parser.add_argument("--uuid")
    args = cli.parse_args()
    if args.task == "run":
        run(args)
    else:
        stage(args.source, args.destination, args.task == "extend")


if __name__ == "__main__":
    main()
