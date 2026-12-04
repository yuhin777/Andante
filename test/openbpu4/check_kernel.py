#!/usr/bin/env python3
"""Verify architectural retirement and transaction edges from the same run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from kernel import BASE, fp32, product, result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(build, mode):
    events = {int(pc): event for pc, event in
              json.loads((build / "events.json").read_text()).items()}
    image = [int(word, 16) for word in (build / "kernel.hex").read_text().splitlines()]
    commits = defaultdict(list)
    requests = defaultdict(list)
    begins, ends, done, finished = [], [], [], []
    for line in (build / "kernel.log").open():
        match = re.search(r"\bOB4_(WB|REQ|DONE|CTA_BEGIN|CTA_END|KERNEL_PASS)\b", line)
        if not match:
            continue
        fields = dict(re.findall(r"(\w+)=\s*([0-9a-fA-F]+)", line[match.end():]))
        cycle = int(fields["cycle"])
        kind = match[1]
        if kind == "KERNEL_PASS":
            finished.append(cycle)
        elif kind == "DONE":
            done.append(cycle)
        elif kind == "CTA_BEGIN":
            begins.append((cycle, int(fields["id"])))
        elif kind == "CTA_END":
            ends.append((cycle, int(fields["id"])))
        else:
            pc = int(fields["pc"], 16)
            if kind == "REQ":
                require(pc in events, f"unexpected custom request at {pc:x}")
                requests[pc].append((cycle, int(fields["op"])))
            elif pc in events:
                require(int(fields["insn"], 16) == image[(pc-BASE)//4],
                        f"retired wrong instruction at {pc:x}")
                commits[pc].append((cycle, fields))

    require(len(finished) == 1, "program never reached its MAT4X4-dependent success path")
    if mode == "baseline":
        print(f"PASS OpenBPU3 MAT4X4 packed FP16 result (cycle {finished[0]})")
        return

    begin_ids = [tag for _, tag in begins]
    cta_count = 1 if mode == "cross-k" else 2
    require(len(begins) == len(ends) == cta_count, f"CTA begins/ends {begins}/{ends}")
    require(begin_ids == [tag for _, tag in ends], f"CTA ownership {begins}/{ends}")
    if cta_count == 2:
        require(begins[0][0] < ends[0][0] < begins[1][0] < ends[1][0],
                "CTA allocation and release overlapped")
    timeline = {}
    for pc, event in events.items():
        require(len(commits[pc]) == 1, f"{event} at {pc:x} retired {len(commits[pc])} times")
        cycle, fields = commits[pc][0]
        timeline[event] = cycle
        data = int(fields["data"], 16)
        lanes = [(data >> (32*i)) & 0xffffffff for i in range(32)]
        require(int(fields["warp"]) == 0, f"wrong physical warp for {event}")
        word = image[(pc-BASE)//4]
        if word & 127 == 0x5b:
            require(len(requests[pc]) == 1, f"{event} at {pc:x} requests {requests[pc]}")
            req_cycle, op = requests[pc][0]
            require(op == (word >> 12) & 7 and req_cycle <= cycle,
                    f"{event} request metadata or ordering at {pc:x}")
            require(int(fields["rd"]) == (word >> 7) & 31, f"wrong destination for {event}")
        if event in ("start", "start2", "nested_start", "end", "end2", "mat4x4"):
            continue
        require(int(fields["mask"], 16) == 0xffffffff, f"{event} mask {fields['mask']}")
        if event == "tid":
            expected = list(range(32))
        elif event == "independent":
            expected = list(range(73, 105))
        elif event.startswith(("column", "copy")):
            column = int(re.search(r"\d+$", event)[0])
            expected = [result(row, column) for row in range(32)]
        elif re.fullmatch(r"(sum|overwrite)_(column|copy)\d+", event):
            column = int(re.search(r"\d+$", event)[0])
            expected = [fp32(product(row, column, 1) +
                             (product(row, column, 0) if event.startswith("sum_") else 0))
                        for row in range(32)]
        elif event == "fresh_read":
            expected = [0xffffffff] * 32
        else:
            expected = [0] * 32
        for lane, (observed, want) in enumerate(zip(lanes, expected)):
            require(observed == want,
                    f"{event} lane {lane} cycle {cycle}: got {observed:08x}, expected {want:08x}")

    require(len(done) == 3, f"expected one backend completion per MMA, got {done}")
    if mode == "cross-k":
        require(begins[0][0] <= timeline["first"] < done[0] < timeline["first_wait"] <
                timeline["accumulate"] < done[1] < timeline["sum_wait"] <
                timeline["sum_column0"] <= timeline["sum_copy63"] < timeline["overwrite"] <
                done[2] < timeline["overwrite_wait"] < timeline["overwrite_column0"] <=
                timeline["overwrite_copy63"] <= ends[0][0], f"cross-K ordering: {done}")
        print("PASS OpenBPU4 cross-K: 48 warp stores, 2048 accumulated FP32 values and "
              "2048 overwritten FP32 values, including dependent copies")
        print(f"launch WB {timeline['first']}/{timeline['accumulate']}/{timeline['overwrite']}, "
              f"backend completions {done}")
        return

    require(timeline["launch"] < timeline["independent"] < done[0] < timeline["wait"],
            f"independent commit or wait crossed completion boundary: {done[0]}")
    require(timeline["wait"] < timeline["nested_start"] < timeline["column0"] and
            timeline["copy63"] < timeline["launch2"], "TMEM read order")
    require(timeline["launch2"] < done[1] <= timeline["launch3"] < done[2] < ends[0][0],
            f"consecutive launch or CTA drain failed: completions {done}")
    require(begins[1][0] <= timeline["fresh_wait"] < timeline["fresh_read"] <= ends[1][0],
            "stale-read probe ran outside the fresh CTA")
    print("PASS OpenBPU4 MAT4X4, 24 warp stores, 2048 exact FP32 loads and dependent copies, "
          "three MMA completions, two CTA releases")
    print(f"launch WB {timeline['launch']}, independent WB {timeline['independent']}, "
          f"backend completion {done[0]}, wait WB {timeline['wait']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "integrated", "cross-k"))
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    check(args.build, args.mode)
