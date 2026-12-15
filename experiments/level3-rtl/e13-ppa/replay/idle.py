"""Measure a quiescent client after a real completed transaction and drain."""

import argparse
import hashlib
import json
from pathlib import Path


def extend(path):
    original = path / "tiny.hex"
    meta = json.loads((path / "tiny.json").read_bytes())
    data = original.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("Input digest")
    tail = data.splitlines(keepends=True)[meta["end"] :]
    if len(tail) < 4 or len(set(tail[-4:])) != 1:
        raise ValueError("Need a stable idle input and expected output")
    # Include a settling guard longer than the score and merge pipelines.
    guard = 128
    cycles = 1024
    data += tail[-1] * (guard + cycles)
    begin = meta["samples"] + guard
    meta.update(
        name="idle",
        begin=begin,
        end=begin + cycles,
        samples=begin + cycles,
        cycles=cycles,
        counters=dict.fromkeys(meta["counters"], 0),
        sha256=hashlib.sha256(data).hexdigest(),
        phase_cycles=dict(idle=cycles),
        spans=[["idle", begin, begin + cycles]],
        groups=[],
        merge_begins=[],
    )
    del meta["events_sha256"]
    del meta["start"]
    (path / "idle.hex").write_bytes(data)
    (path / "idle.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    extend(parser.parse_args().traces)
