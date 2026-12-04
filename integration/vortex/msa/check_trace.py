#!/usr/bin/env python3
"""Check both MSA CTAs at RTL interfaces and print timing in core cycles."""
import argparse
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(line):
    return dict(word.split("=", 1) for word in line.split()[1:] if "=" in word)


def verify(log):
    buffers, expected_ids, events = {}, {}, []
    for line in log.splitlines():
        if line.startswith("MSA_BUFFER "):
            f = fields(line)
            buffers[int(f["case"])] = {k: int(v, 0) for k, v in f.items()}
        elif line.startswith("MSA_RESULT "):
            f = fields(line)
            expected_ids[int(f["case"])] = tuple(map(int, f["expected"].split(",")))
        elif line.startswith("VBW_EDGE "):
            f = fields(line)
            events.append((int(f.pop("tick")), f.pop("event"), f))
    require("MSA errors=0" in log and set(buffers) == set(expected_ids) == {0, 1},
            "missing successful numerical checks or buffer addresses")
    starts = [i for i, (_, kind, f) in enumerate(events)
              if kind == "window" and f["store"] == "1" and f["base"] == "496"]
    require(len(starts) == 2, "expected one scale-window store per CTA")
    require(expected_ids[0][0] != expected_ids[1][0], "historical winners must differ")
    for c in range(2):
        b = buffers[c]
        trace = events[starts[c]:starts[c + 1] if c == 0 else len(events)]
        groups = {}
        for t, kind, f in trace:
            groups.setdefault(kind, []).append((t, f))
        def times(kind):
            return [t for t, _ in groups[kind]]
        command = groups["cmd"]
        flags = [1, 3] * 6 + ([0, 0, 0] + [2] * 7) * 2
        require([int(f["flags"], 16) for _, f in command] == flags and
                all(f["status"] == "0" for _, f in command), f"case {c} MMA descriptors")
        require(len(groups["dot"]) == 64 * len(command), f"case {c} dot count")
        require(sum(int(f["mask"], 16).bit_count() for _, f in groups["ack"]) == 512 * len(command),
                f"case {c} D acknowledgement count")
        require(sum(int(f["mask"], 16).bit_count() for _, f in groups["d_write"]) == 512 * len(command),
                f"case {c} D grant count")
        require(len(groups["smem"]) == len(groups["smem_rsp"]) == 24 * len(command),
                f"case {c} SMEM refill count")
        barriers = [(t, f["addr"]) for t, f in groups["txbar"] if f["mma"] == "1"]
        require(barriers == [(t, f["addr"]) for t, f in groups["bar"]]
                and [addr for _, addr in barriers] == [f["bar"] for _, f in command],
                f"case {c} MMA barrier transfer")
        copies = [t for t, f in groups["txbar"] if f["mma"] == "0"]
        require(len(copies) == len(groups["dxa_issue"]) == len(command), f"case {c} copy count")
        require(len(groups["window"]) == 43 and len(groups["win_beat"]) == 43 * 16,
                f"case {c} explicit x16 windows")

        size = b["panel_bytes"]
        panels = list(range(b["score"], b["score"] + 12 * size, size))
        for block in expected_ids[c]:
            for base, count in [(b["k"], 2), (b["v"], 8)]:
                start = base + block * count * size
                panels.extend(range(start, start + count * size, size))
        # Compare every read on the DXA global bus, including duplicate/extra reads.
        required = Counter(addr for panel in panels for addr in range(panel, panel + size, 64))
        actual = Counter(int(f["addr"], 16) for _, f in groups["dxa_read"])
        require(actual == required and all(f["bytes"] == "64" for _, f in groups["dxa_read"]),
                f"case {c} actual DXA addresses differ from independent selected blocks")
        require(sum(int(f["be"], 16).bit_count() for _, f in groups["dxa_stage"]) == len(panels) * size,
                f"case {c} bytes staged into SMEM")
        selected_edges = [t for t, f in groups["lsu_write"]
                          if b["indices"] <= int(f["addr"], 16) < b["indices"] + 8]
        kv_edges = [t for t, f in groups["dxa_read"] if int(f["addr"], 16) >= b["k"]]
        require(len(selected_edges) == 2 and max(selected_edges) < min(kv_edges),
                f"case {c} KV read before both selected IDs were written")
        output_bytes, output_edges = Counter(), []
        for t, f in groups["lsu_write"]:
            addr, be = int(f["addr"], 16), int(f["be"], 16)
            for off in range(4):
                if (be >> off) & 1 and b["output"] <= addr + off < b["output"] + b["output_bytes"]:
                    output_bytes[addr + off] += 1
                    output_edges.append(t)
        require(output_bytes == Counter(range(b["output"], b["output"] + b["output_bytes"])),
                f"case {c} final output byte strobes")
        first = times("dot")[0]
        # The pinned rtlsim advances time once per half cycle. Transfers on
        # rising edges have a common phase even when service is intermittent.
        require(all((t - first) % 2 == 0 for t, _, _ in trace),
                "trace events disagree on the rising-edge phase")
        last = max(output_edges)
        dots = set(times("dot"))
        active_copies = [(start, end) for (start, _), end in zip(groups["dxa_issue"], copies)]
        staged = set(times("dxa_stage"))
        live_overlap = sum(any(a <= t <= z for a, z in active_copies) for t in dots)
        print(f"case {c} selected {expected_ids[c]}, {len(actual)} distinct 64-byte lines, "
              f"{len(command)} MMAs, {len(dots)} dot edges, {len(output_bytes)} output bytes")
        print(f"  tick cmd={command[0][0]} dot={first} score_bar={barriers[11][0]} "
              f"ids_written={max(selected_edges)} first_K_read={min(kv_edges)} "
              f"final_bar={barriers[-1][0]} final_store={last}")
        print(f"  cycles cmd-to-store={(last - command[0][0]) // 2} "
              f"dot-to-store={(last - first) // 2} dot-while-DXA-live={live_overlap} "
              f"dot-with-DXA-write={len(dots & staged)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    verify(parser.parse_args().log.read_text())
