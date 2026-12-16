"""Use a bounded E12 prefix or the full first CSA pair at the same shape and line service as the merge fixture."""

import argparse
import ctypes
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "openbpu4/test/folded/score"))
from quad_inputs import Evidence, require, sha
from quad_vectors import exact


def lines(records, query):
    """Per group, pack two contiguous K64 planes, scales and optional weights."""
    require(len(records) % 16 == 0, "group extent")
    for offset in range(0, len(records), 16):
        group = records[offset : offset + 16]
        for begin, end in ((0, 32), (32, 64), (64, 68), (68, 72)):
            if begin == 68 and not query:
                continue
            data = b"".join(word[begin:end] for word in group)
            for i in range(0, len(data), 64):
                yield struct.unpack("<16I", data[i : i + 64])


def prepare(e13, name):
    profile = "csa" if name == "full-csa" else name
    proof = json.loads((e13 / "20261215-v2-cim-d32/workload/inputs.json").read_text())[
        profile
    ]
    e12 = e13.parent.parent / "e12-kernel-performance/results"
    evidence = Evidence(e12, profile, proof)
    inputs = evidence.requests()
    q, keys, lengths = inputs[0]
    limits = list(lengths[:2]) if name == "full-csa" else [1048, 1050]
    require(max(limits) <= min(lengths[:2]), "unavailable prefix")
    count = (max(limits) + 15) // 16 * 16
    ranks = evidence.raw("ranks0.bin")
    require(len(ranks) == 4 * sum(sum(req[2][:2]) for req in inputs), "archive ranks")
    fma = ctypes.CDLL(None).fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    path = Path(name + ".panel")
    with path.open("w") as out:
        print(*limits, file=out)
        for line in lines(q[:128], True):
            print(*line, file=out)
        for line in lines(keys[:count], False):
            print(*line, file=out)
        all_ids = []
        for r, stop in enumerate(limits):
            values = []
            for i in range(stop):
                _, code = exact(q[r * 64 : r * 64 + 64], keys[i], 64, fma)
                (archived,) = struct.unpack_from("<I", ranks, 4 * (2 * i + r))
                require(archived == code, f"rank mismatch at row {r}, key {i}")
                values.append(code)
            print(*values, file=out)
            winners = sorted(range(stop), key=lambda i: (values[i], i), reverse=True)[
                :512
            ]
            all_ids.extend(sorted(winners))
        print(*all_ids, file=out)
    print(name, proof["path"], "packed", proof["packed_sha256"], "panel", sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e13", type=Path)
    parser.add_argument("name", choices=("csa", "dots3", "full-csa"))
    args = parser.parse_args()
    prepare(args.e13.resolve(), args.name)
