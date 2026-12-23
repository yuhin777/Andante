"""Held-out Native Serial and Pipeline sweep on 16 distinct private requests."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Unmodified prepared capture bundle")
    parser.add_argument("out", type=Path)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--workload", choices=("mistral", "glm"), required=True)
    parser.add_argument("--context", choices=(131072, 262144), type=int, required=True)
    parser.add_argument("--offset", type=int, choices=(200000, 300000, 400000), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle.resolve()))
    import prepared
    import capture
    import torch
    from reference import metadata
    manifest = prepared.suite.validate(args.bundle.resolve())
    if torch.cuda.device_count() != 1 or not __debug__:
        raise ValueError("Expose one board and enable assertions")
    props = torch.cuda.get_device_properties(0)
    capture.check_mode("measure", props.name, (props.major, props.minor), props.multi_processor_count,
                       str(props.uuid), args.uuid)
    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    args.out.mkdir()
    requests = []
    for i in range(16):
        print("Preparing private request", i, flush=True)
        requests.append(prepared.Request(torch, args.workload, args.context,
                                         20261210 + args.offset + 97 * i, i == 0))
    if (len({r.record["weights_sha256"] for r in requests}) != 1
            or len({r.record["inputs_sha256"] for r in requests}) != 16
            or len({r.record["ids_sha256"] for r in requests}) != 16):
        raise ValueError("Invalid layer or duplicate requests")
    prepared.benchmark.save(args.out / "requests.json", dict(
        schema="sm120.holdout.v1", workload=args.workload, context=args.context,
        offset=args.offset, manifest=manifest, device=device, requests=[r.record for r in requests]))
    for b in range(1, 17):
        print("Verifying and timing prefix", b, flush=True)
        case = prepared.run_case(torch.cuda, requests[:b], "confirm", device)
        prepared.benchmark.save(args.out / f"b{b}.json", case)


if __name__ == "__main__":
    main()
