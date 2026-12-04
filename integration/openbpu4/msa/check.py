#!/usr/bin/env python3
"""Validate two real CTAs against the Vortex oracle, including LSU byte strobes."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import struct

PANEL_BASE = 0x10000000
PANEL_BYTES = 3072
RESULT_BASE = 0x1002a200
RESULT_BYTES = 96
FIELD = re.compile(r"(\w+)=\s*([a-fA-F0-9]+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_oracle(path):
    oracle = []
    pattern = r"case (\d+) scores (\S+) (\S+) (\S+) IDs (\d+) (\d+) output((?: [0-9a-f]{4}){16})"
    for m in re.finditer(pattern, path.read_text()):
        require(int(m[1]) == len(oracle), "unordered oracle cases")
        oracle.append((tuple(map(float, m.group(2, 3, 4))), tuple(map(int, m.group(5, 6))),
                       tuple(int(word, 16) for word in m[7].split())))
    require(len(oracle) == 2 and oracle[0][1] != oracle[1][1], "missing distinct references")
    return oracle


def edges(path):
    with path.open() as stream:
        for line in stream:
            if line.startswith("OB4_"):
                name = line[4:line.index(" ")]
                fields = dict(FIELD.findall(line))
                yield name, int(fields.pop("cycle")), fields


def check_result(stores, c, want):
    start = RESULT_BASE + c * RESULT_BYTES
    actual = bytearray(RESULT_BYTES)
    written = {}
    for cycle, fields in stores:
        word_addr = int(fields["addr"], 16) & ~7
        data, mask = int(fields["data"], 16), int(fields["mask"], 16)
        for b in range(8):
            off = word_addr + b - start
            if mask & (1 << b) and 0 <= off < RESULT_BYTES:
                require(off not in written, f"case {c} duplicate result byte at {off}")
                written[off] = cycle
                actual[off] = (data >> (8*b)) & 255
    require(set(written) == set(range(RESULT_BYTES)), f"case {c} missing result stores")
    observed = (struct.unpack_from("<3f", actual, 40), struct.unpack_from("<2I", actual, 52),
                struct.unpack_from("<16H", actual, 64))
    require(observed == want, f"case {c}: observed {observed}, expected {want}")
    require(struct.unpack_from("<I", actual, 60)[0] == 0, f"case {c} kernel error")
    require(struct.unpack_from("<10I", actual) == tuple(range(10)), f"case {c} stage markers")
    output_edges = [written[i] for i in range(64, 96)]
    return max(written[i] for i in range(52, 60)), min(output_edges), max(output_edges)


def duration(starts, ends):
    require(len(starts) == len(ends) and all(a <= b for a, b in zip(starts, ends)),
            "unmatched time intervals")
    return sum(b - a for a, b in zip(starts, ends))


def verify(build):
    oracle = read_oracle(build / "oracle.log")
    panels = (build / "panels.bin").read_bytes()
    boundaries, releases, polls, returns = [], [], [], []
    for name, edge, f in edges(build / "host.log"):
        if name == "CTA_BEGIN":
            boundaries.append(edge)
        elif name == "CTA_END":
            releases.append(edge)
        elif name == "REQ" and int(f["op"]) == 13:
            polls.append((edge, f["pc"]))
        elif name == "WB" and (int(f["insn"], 16) & 0xfe00707f) == 0x0200505b:
            vector = int(f["data"], 16)
            value = vector & 0xffffffff
            require(value in (0, 1) and vector == sum(value << (32*i) for i in range(32)),
                    f"bad phase-test result at {edge}")
            returns.append((edge, f["pc"], value))
    require(len(boundaries) == len(releases) == 2 and
            boundaries[0] < releases[0] < boundaries[1] < releases[1], "CTA lifetimes")
    require([p for _, p in polls] == [p for _, p, _ in returns], "phase test retirement")
    groups = [defaultdict(list), defaultdict(list)]
    passed = False
    for name, edge, f in edges(build / "backend.log"):
        if name == "KERNEL_PASS":
            passed = True
        if name in ("LSU_STORE", "DRAM_WRITE"):
            address = int(f["addr"], 16) & ~7
            mask = int(f["mask"], 16)
            for byte in range(8):
                offset = address + byte - RESULT_BASE
                if (mask >> byte) & 1 and 0 <= offset < 2 * RESULT_BYTES:
                    owner = offset // RESULT_BYTES
                    require(boundaries[owner] <= edge <= releases[owner],
                            f"{name} at {edge} overwrote another CTA's result byte {offset}")
        for c in range(2):
            if boundaries[c] <= edge <= releases[c]:
                groups[c][name].append((edge, f))
    require(passed, "missing program completion")
    for c, g in enumerate(groups):
        def times(key):
            return [edge for edge, _ in g[key]]

        ids_edge, first_store, final_store = check_result(g["LSU_STORE"], c, oracle[c])
        check_result(g["DRAM_WRITE"], c, oracle[c])
        ids = oracle[c][1]
        panel_ids = list(range(12*c, 12*c + 12))
        for block in ids:
            panel_ids.extend(range(24 + 2*block, 26 + 2*block))
            panel_ids.extend(range(30 + 8*block, 38 + 8*block))
        starts = [int(f["src"], 16) for _, f in g["CPSTART"]]
        require(starts == [PANEL_BASE + PANEL_BYTES*i for i in panel_ids], f"case {c} panel selection")
        first_k = g["CPSTART"][12][0]
        require(ids_edge < first_k, f"case {c} KV DMA preceded selected-ID write")
        require(len(starts) == len(g["CPDONE"]) == 32 and len(g["CPWRITE"]) == 32*24,
                f"case {c} copy counts")
        reads = [(int(f["addr"], 16), int(f["cmd"])) for _, f in g["DRAM_READ"]
                 if PANEL_BASE <= int(f["addr"], 16) < PANEL_BASE + len(panels)]
        require(reads == [(addr + off, 2) for addr in starts for off in range(0, PANEL_BYTES, 64)],
                f"case {c} bus bursts")
        beats = [(int(f["addr"], 16), int(f["data"], 16)) for _, f in g["DRAM_BEAT"]
                 if PANEL_BASE <= int(f["addr"], 16) < PANEL_BASE + len(panels)]
        expected_beats = [(address, struct.unpack_from("<Q", panels, address - PANEL_BASE)[0])
                          for start in starts for address in range(start, start + PANEL_BYTES, 8)]
        require(beats == expected_beats, f"case {c} external panel response addresses or data")
        for i, start in enumerate(starts):
            dst = int(g["CPSTART"][i][1]["dst"], 16)
            for line, (_, f) in enumerate(g["CPWRITE"][24*i:24*i+24]):
                off = start - PANEL_BASE + line*128
                require(int(f["line"]) == dst//128 + line and
                        int(f["data"], 16) == int.from_bytes(panels[off:off+128], "little"),
                        f"case {c} panel {i} line {line} staging")

        commands = g["MSA_CMD"]
        flags = [1, 3]*6 + ([0, 0, 0] + [2]*7)*2
        require([int(f["flags"], 16) for _, f in commands] == flags, f"case {c} MMA sequence")
        for _, f in commands:
            require(int(f["d"]) == 0 and int(f["b"]) == int(f["a"]) + 1024, "MMA layout")
            if int(f["flags"], 16) & 1:
                require((int(f["sa"]), int(f["sb"])) == (496, 497), "MXFP4 scale columns")
        require(len(g["ACK"]) == 32*512 and len(g["DOTISSUE"]) == 32*64, "MMA issue/ack counts")
        require(times("ACCEPT") == times("MSA_CMD") and times("DONE") == times("RETIRE"), "MMA edges")
        for op, slot, expected in [(1, 2, times("DONE")), (8, 1, times("CPDONE"))]:
            require([(e, int(f["slot"])) for e, f in g["CREDIT"] if int(f["op"]) == op] ==
                    [(e, slot) for e in expected], "barrier completion routing")

        loads = [edge for edge, f in g["WIN"] if int(f["store"]) == 0]
        require(len(loads) == 42 and len(g["RDATA"]) == len(loads)*16, "result window counts")
        require([(f["base"], f["store"]) for _, f in g["WIN"] if f["store"] == "1"] ==
                [("496", "1")], "scale initialization")
        wait_starts, wait_ends = [], []
        active = False
        for (req, _), (ret, _, ready) in zip(polls, returns):
            if not (boundaries[c] <= req <= releases[c]):
                continue
            if not active:
                wait_starts.append(req)
                active = True
            if ready:
                wait_ends.append(ret)
                active = False
        require(not active and len(wait_ends) == 64, "phase wait count")
        compute = times("DOTISSUE")
        intervals = list(zip(times("CPSTART"), times("CPDONE")))
        score_overlaps = []
        for lower in range(0, 12, 2):
            start, end = intervals[lower + 1]
            score_overlaps.append(sum(start <= t <= end for t in compute[64*lower:64*(lower+1)]))
        require(all(score_overlaps), f"case {c} missing score-panel overlap: {score_overlaps}")
        overlap = sum(any(a <= t <= b for a, b in intervals) for t in compute)
        writes = set(times("CPWRITE"))
        bus_beats = {t for t, f in g["DRAM_BEAT"]
                     if PANEL_BASE <= int(f["addr"], 16) < PANEL_BASE + len(panels)}
        simultaneous_writes = len(set(compute) & writes)
        simultaneous_beats = len(set(compute) & bus_beats)
        for lower in range(0, 12, 2):
            issues = set(compute[64*lower:64*(lower+1)])
            require(issues & writes and issues & bus_beats,
                    f"case {c} no physical data movement during score MMA {lower}")
        exchange_stores = [t for t, f in g["LSU_STORE"] if
                           0x1002a000 <= int(f["addr"], 16) < 0x1002a080]
        base = RESULT_BASE + c * RESULT_BYTES
        markers = {int(f["addr"], 16) - base: t for t, f in g["LSU_STORE"]
                   if base <= int(f["addr"], 16) < base + 40}
        score = markers[8] - commands[0][0]
        qk = markers[12] - markers[8] + markers[24] - markers[20]
        softmax = markers[16] - markers[12] + markers[28] - markers[24]
        pv = markers[20] - markers[16] + markers[32] - markers[28]
        combine = final_store - markers[32]
        stack_stores = sum(0x10030000 <= int(f["addr"], 16) < 0x10039000
                           for _, f in g["LSU_STORE"])
        print(f"case {c} scores {oracle[c][0]}, IDs {ids}, 16 exact BF16 outputs")
        print(f"  cycles cmd-to-store={final_store-commands[0][0]} "
              f"panel={duration(times('CPSTART'),times('CPDONE'))} "
              f"mma={duration(times('ACCEPT'),times('DONE'))} "
              f"sync={duration(wait_starts,wait_ends)} "
              f"read={duration(loads,times('RDATA')[15::16])} dot-while-copy-live={overlap} "
              f"dot-with-copy-write={simultaneous_writes} dot-with-bus-beat={simultaneous_beats}")
        print(f"  software regions score={score} qk={qk} softmax={softmax} pv={pv} combine={combine}")
        print(f"  XOR-exchange LSU stores={len(exchange_stores)} "
              f"lane-stack LSU stores={stack_stores} "
              f"final output first-to-last store={final_store-first_store} cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    verify(parser.parse_args().build)
