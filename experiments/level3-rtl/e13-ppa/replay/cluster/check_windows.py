"""Compare continuous XOR cuts with the checked hex solver and a parked cluster fixture."""

import csv
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_event import BASE, DIMS, HERE, N, fixture, text


def packed(samples):
    out = bytearray()
    previous = [0] * 295
    for sample in samples:
        words = [(v >> (32 * i)) & 0xFFFFFFFF
                 for v, count in zip(sample, (31, 132, 132), strict=True) for i in range(count)]
        delta = [(i, v ^ previous[i]) for i, v in enumerate(words) if v != previous[i]]
        out.extend(struct.pack("<H", len(delta)))
        for row in delta:
            out.extend(struct.pack("<HI", *row))
        previous = words
    return out


def parked():
    # One inverted flop and one inverter on ARREADY. Both IRAMs write all
    # ones, then read on the last captured edge, pending into the warmup.
    pi = list(range(3, 978))
    q, inv, nn = 978, 979, 980
    status = (1 << 889) | (0x7FFF << 3327)
    mask = (1 << 3471) - 1 + sum(1 << i for i in (3552, 3553, 3635, 4213))
    po = [(status >> i) & 1 for i in range(4214)]
    banks = []
    for role, count in {**BASE, "l2tag": 1}.items():
        depth, width = DIMS[role]
        aw = (depth - 1).bit_length()
        for _ in range(count):
            re, we = (pi[20], pi[368]) if role == "iram" else (0, 0)
            lanes = 4 if role == "l2tag" else (width + 7) // 8
            banks.append(text(role, depth, width, aw, re, we, *([0] * (2 * aw)),
                              *([1] * (lanes + width)), *range(nn, nn + width)))
            nn += width
    graph = [text(nn, 975, 4214, 1, 1, len(banks)), text(*pi), text(*po),
             text(0, q), text(inv, 1, 1, pi[445]), *banks]
    # The invalid RDATA payload must stay high. Host ticks 0 and 1 have
    # AWREADY/WREADY = 1/1 and 0/0, respectively, and ARREADY = 0.
    common = 9 | (1 << 900)
    trace = [(0, status, 0), (common | (1 << 368) | (3 << 966), status, mask),
             (common | (1 << 20), status, mask)]
    return graph, trace


def run(tmp):
    exe = tmp / "event"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    HERE / "event.cpp", "-o", exe], check=True)
    for name in ("stage", "idle"):
        (tmp / name).mkdir()

    def replay(data, *flags, size=N, lo=1, hi=None, error=None):
        (tmp / "trace").write_bytes(data)
        p = subprocess.run([exe, "graph", "trace", "full", "0", str(size), str(lo),
                            str(hi or size), "banks", *map(str, flags)],
                           cwd=tmp, capture_output=True, text=True)
        if error:
            assert p.returncode and error in p.stderr, (flags, p.stderr)
        else:
            assert p.returncode == 0, p.stderr
            return [(tmp / name).read_bytes() for name in ("full", "banks")]

    graph, _, _, golden = fixture("andante-sync")
    (tmp / "graph").write_text("\n".join(graph))
    trace, _, _ = golden(0)
    ascii_trace = "\n".join(trace).encode()
    fields = [tuple(int(x, 16) for x in row.split()) for row in trace]
    stream = packed([(x, y | (((1 << 4214) - 1) ^ m), m if i else 0)
                     for i, (x, y, m) in enumerate(fields)])
    full = replay(ascii_trace)
    for lo, hi in [(1, N), (2, 3), (3, 19), (12, N)]:
        want = replay(ascii_trace, lo=lo, hi=hi)
        assert replay(stream, "--xor", "--stage", lo, hi, "stage") == full
        assert [(tmp / "stage" / name).read_bytes() for name in ("activity.tc", "banks.tsv")] == want
    clipped = replay(ascii_trace, lo=4, hi=N-2)
    assert replay(stream, "--stage", 12, N-2, "stage", "--xor", lo=4, hi=N-2) == clipped
    assert [(tmp / "stage" / name).read_bytes() for name in ("activity.tc", "banks.tsv")] == replay(
        ascii_trace, lo=12, hi=N-2)
    for index in (30, 162, 294):
        replay(struct.pack("<HHI", 1, index, 1 << 31), "--xor", error="padding")
    for data, reason in [(stream[:-1], "short XOR"), (stream + b"x", "extra samples"),
                         (packed(fields), "unmasked XOR reset"),
                         (struct.pack("<HHI", 1, 0, 0), "invalid XOR"),
                         (struct.pack("<HHIHI", 2, 1, 1, 1, 2), "invalid XOR")]:
        replay(data, "--xor", error=reason)
    replay(stream, "--xor", "--stage", 1, N + 1, "stage", error="invalid stage")

    graph, trace = parked()
    (tmp / "graph").write_text("\n".join(graph))
    data = packed(trace)
    opts = ["--xor", "--stage", 2, 3, "stage", "--idle", 1, 5, 175000, "idle"]
    wrong = [trace[0], (0, 0, 1), *trace[1:]]
    replay(packed(wrong), "--xor", "--idle", 2, 5, 175000, "idle", size=4, lo=2,
           error="unmasked XOR reset")
    assert replay(data, *opts, size=3) == replay(data, "--xor", size=3)
    assert (tmp / "stage/banks.tsv").read_text().splitlines()[:2] == ["iram 1 0 0 0"] * 2
    assert (tmp / "idle/banks.tsv").read_text().splitlines()[:2] == ["iram 175000 0 0 0"] * 2
    nets = (tmp / "idle/activity.tc").read_text().splitlines()
    assert all(nets[i] == "0 175000" for i in [903, 978, 980, 1044])
    # Generate READY independently by placing slots on the next core edge.
    # Include host tick 6 as the predecessor to the measured block.
    for pin, period, denied in [(445, 5, 0), (966, 7, 1), (967, 3, 2)]:
        levels = bytearray(175001)
        for slot in range((175006 * 3333) // 5000 + 1):
            edge = (slot * 5000 + 3332) // 3333
            if edge >= 6:
                levels[edge - 6] = slot % period != denied
        changes = sum(a != b for a, b in zip(levels, levels[1:]))
        assert nets[pin + 3] == text(changes, sum(levels[1:]))
    with (tmp / "idle/stability.tsv").open() as f:
        blocks = list(csv.DictReader(f, delimiter="\t"))
    assert [int(b["start"]) for b in blocks] == [2, 7, 175007, 350007]
    assert all(b["toggling"] == "4" and b["qualified_end_bits"] == "3475" for b in blocks[1:])
    x, y, m = trace[-1]
    for last, reason in [((x, y ^ 1, m), "mismatch sample"), ((x, y, m ^ 1), "output mask"),
                         ((x ^ (1 << 445), y, m), "service phase"), ((x ^ 8, y, m), "not parked"),
                         ((x ^ (1 << 20), y, m), "idle bank command")]:
        replay(packed(trace[:-1] + [last]), *opts, size=3, error=reason)
    replay(data, "--idle", 1, 5, 17, "idle", size=3, error="invalid idle")
    replay(data, "--idle", 1, 0, 175000, "idle", size=3, error="invalid idle")
    # A write address was accepted on host tick 0, with no completion.
    po = graph[2].split()
    po[3553] = str(3 + 368)
    (tmp / "graph").write_text("\n".join(graph[:2] + [text(*po)] + graph[3:]))
    lost = [trace[0], (trace[1][0], y | (1 << 3553), m), trace[2]]
    replay(packed(lost), *opts, size=3, error="outstanding AXI")
    graph[3] = text(978, 978)
    (tmp / "graph").write_text("\n".join(graph))
    replay(data, *opts, size=3, error="not settled")
    print("PASS XOR, five continuous cuts, parked continuation and invalid inputs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with TemporaryDirectory(prefix="event-windows-") as directory:
        run(Path(directory))
