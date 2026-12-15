"""Measure the count and map stage on two query counts bracketing Q1024."""

import argparse
from pathlib import Path
import sys

import pynvml
import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--length-k", type=int, choices=(96, 384), required=True)
    parser.add_argument("--rows", type=int, choices=(768, 1280), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.baseline.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "sm120/kernels/csa"))
    from batch import Batch
    import reference
    from sweep import measure, memory_phase, save

    if not __debug__:
        raise RuntimeError("The E1 reference requires Python assertions")
    torch.backends.cuda.matmul.allow_tf32 = False
    record = dict(environment=reference.metadata(), batch=32, rows_per_request=args.rows,
                  length=args.length_k * 1024, seed=1009, memory={})
    with memory_phase("fixture", record):
        case = Batch(32, record["length"], record["seed"], rows=args.rows, compact=True)
        record["fixture_sha256"] = case.fixture_fingerprints()
    with memory_phase("validation", record):
        record["correctness"] = case.validate()
    pynvml.nvmlInit()
    try:
        _, _, device = reference.nvml_device(0)
        for name in ("uninstrumented", "marked"):
            with memory_phase(name, record):
                record[name] = measure(case, record["correctness"], device, marked=name == "marked")
    finally:
        pynvml.nvmlShutdown()
    record["status"] = "ok"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"b32-h{args.length_k}k-q{args.rows}.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, record)


if __name__ == "__main__":
    main()
