#!/usr/bin/env python3
"""Compare the drained DDR image with the host oracle and catch stray writes."""
import argparse
import math
from pathlib import Path
import struct

DDR_BYTES = 16 << 20
RECORD = struct.Struct("<10I3f2II16H")
IDEAL = struct.Struct("<16d")
FIELDS = (["stage[%d]" % i for i in range(10)] + ["score[%d]" % i for i in range(3)]
          + ["id[0]", "id[1]", "errors"] + ["output[%d]" % i for i in range(16)])


def read(path, size):
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"{path} contains {len(data)} bytes, expected {size}")
    return data


def check(directory, dump, cores):
    expected = bytearray(read(directory / "ddr.bin", DDR_BYTES))
    oracle = read(directory / "oracle.bin", 4 * 2 * RECORD.size)
    ideal = read(directory / "ideal.bin", 4 * 2 * IDEAL.size)
    stride, = struct.unpack_from("<I", expected, 0x20000)
    actual = read(dump, DDR_BYTES)
    max_error = unshifted_error = 0.0
    for hart in range(cores):
        for case in range(2):
            start = 0x800000 + (hart << 20) + case * RECORD.size
            off = (2 * hart + case) * RECORD.size
            want = oracle[off:off+RECORD.size]
            got = actual[start:start+RECORD.size]
            if got != want:
                differences = [f"{field}={v} (expected {w})"
                               for field, v, w in zip(FIELDS, RECORD.unpack(got), RECORD.unpack(want))
                               if v != w]
                detail = ", ".join(differences) or f"raw bytes {got.hex()} != {want.hex()}"
                raise ValueError(f"core {hart} case {case} mismatch: {detail}")
            expected[start:start+RECORD.size] = want
            dense = IDEAL.unpack_from(ideal, (2 * hart + case) * IDEAL.size)
            for bits, value in zip(RECORD.unpack(got)[-16:], dense):
                output, = struct.unpack("<f", struct.pack("<I", bits << 16))
                error = abs(output - value)
                if not math.isfinite(error):
                    raise ValueError(f"non-finite dense error on core {hart} case {case}")
                max_error = max(max_error, error)
                if not stride or not hart:
                    unshifted_error = max(unshifted_error, error)
    if actual != expected:
        offset = next(i for i, (v, w) in enumerate(zip(actual, expected)) if v != w)
        raise ValueError(f"unexpected write at DDR + {offset:#x}: "
                         f"{actual[offset]:02x} (expected {expected[offset]:02x})")
    print(f"M3 ideal max absolute error: all={max_error:.9g} unshifted={unshifted_error:.9g}")
    if unshifted_error > 0.125:
        raise ValueError("unshifted dense error exceeds 0.125")
    print(f"M3 PASS: {cores} cores, {cores * 2} exact records, no stray DDR writes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="build.sh output directory")
    parser.add_argument("dump", type=Path, help="raw 16 MiB post-drain DDR readback")
    parser.add_argument("--cores", type=int, choices=(1, 2, 4), required=True)
    args = parser.parse_args()
    check(args.directory, args.dump, args.cores)
