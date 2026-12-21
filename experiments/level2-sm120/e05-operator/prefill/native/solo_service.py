"""Compare the original marked Main service to isolated, conditioned graph runs."""

import argparse
from pathlib import Path
import sys


def sample(torch, prepared, capture, args, device, name, length):
    seed = (713 if name == "csa" else 20261210) + args.offset
    request = prepared.Request(torch, name, length, seed, True)
    setup, _ = capture.graph_for(torch, [request.op.prepare], False, False)
    cuda = torch.cuda
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    interval = prepared.benchmark.interval
    arms = ("marked", "after_index", "after_prepare")
    rows = []
    request.clear_outputs()
    request.serial.replay()
    request.verify()
    before = capture.telemetry(device)
    for i in range(-12, 21):
        sample = {}
        for j in range(len(arms)):
            arm = arms[(i + j) % len(arms)]
            if arm == "marked":
                request.serial.replay()
                request.marked.replay()
                cuda.synchronize()
                _, b, _, c = request.events
                sample[arm] = interval(b, c)
            else:
                # Same consumer, same event locations and adjacent stream
                # dependencies. Predecessor work is outside this measurement.
                (request.producer if arm == "after_index" else setup).replay()
                start.record()
                request.consumer.replay()
                end.record()
                end.synchronize()
                sample[arm] = interval(start, end)
        if i >= 0:
            rows.append(sample)
    after = capture.telemetry(device)
    request.verify()
    return dict(device=device, before=before, after=after, request=request.record,
                profile=name, length=length, offset=args.offset, samples_us=rows, verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--offset", type=int, required=True, choices=(200000, 300000, 400000))
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle.resolve()))
    import prepared
    import capture
    import torch
    from reference import metadata
    manifest = prepared.suite.validate(args.bundle.resolve())
    if torch.cuda.device_count() != 1 or not __debug__:
        raise ValueError("Enable assertions and reserve one board")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure", p.name, (p.major, p.minor), p.multi_processor_count,
                       str(p.uuid), args.uuid)
    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    args.out.mkdir()
    for length in prepared.LENGTHS:
        for name in ("csa", *prepared.SHAPES):
            print(length, name, flush=True)
            result = sample(torch, prepared, capture, args, device, name, length)
            result.update(schema="sm120.solo.v1", manifest_sha256=manifest)
            prepared.benchmark.save(args.out / f"{name}-{length}.json", result)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
