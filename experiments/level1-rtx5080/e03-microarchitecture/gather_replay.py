"""Read fixed E1 compressed-cache addresses at several independent read widths."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e01-full-batch"))
from batch import Batch, digest
from sweep import SEED, save


@triton.jit
def read_slots(pool, slots, sums, WIDTH: tl.constexpr):
    # Each single-warp program reads a 16-slot segment, consuming 128 bytes per slot.
    segment = tl.program_id(0)
    word = tl.arange(0, 32)
    group = tl.arange(0, WIDTH)
    for start in range(0, 16, WIDTH):
        index = segment * 16 + start + group
        slot = tl.load(slots + index).to(tl.int64)
        base = slot // 64 * (64 * 584 // 4) + slot % 64 * (576 // 4)
        values = tl.load(pool + base[:, None] + word[None, :])
        tl.store(sums + index, tl.sum(values, 1))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-index", action="store_true", help="Capture one warmed indexer dispatch for Nsight Compute")
    args = parser.parse_args()
    point = json.loads(args.point.read_text())
    assert point["status"] == "ok"
    case = Batch(point["batch"], point["length"], SEED, point["rows_per_request"], compact=True)
    assert case.fixture_fingerprints() == point["fixture_sha256"]
    query, weights = case.prepare()
    case.select(weights)
    if args.profile_index:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        case.select(weights)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert [digest(t) for t in case.ids.chunk(case.batch)] == [r["ids_sha256"] for r in point["correctness"]]
        return
    case.count_and_map()
    assert [digest(t) for t in case.extra.chunk(case.batch)] == [r["slots_sha256"] for r in point["correctness"]]
    pool = case.pools[1].view(torch.int32).flatten()
    slots = case.extra.flatten()
    assert slots.min().item() >= 0 and slots.numel() % 16 == 0
    out = torch.empty_like(slots)
    expected = torch.empty_like(out)
    words = torch.arange(32, device="cuda")
    for offset in range(0, slots.numel(), 8192):
        part = slots[offset:offset + 8192].long()
        base = part // 64 * (64 * 584 // 4) + part % 64 * (576 // 4)
        expected[offset:offset + len(part)] = pool[base[:, None] + words].sum(1).int()
    result = {}
    for width in (1, 2, 4, 8):
        def launch():
            read_slots[(slots.numel() // 16,)](pool, slots, out, WIDTH=width, num_warps=1)
        for _ in range(5):
            launch()
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        samples = []
        for _ in range(13):
            start.record()
            launch()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
        assert torch.equal(out, expected)
        result[width] = dict(samples_ms=samples, payload_GB_s=slots.numel() * 128 / (1e6 * median(samples)))
    save(args.output, dict(point=args.point.stem, slot_hash=digest(slots), roles=result))


if __name__ == "__main__":
    main()
