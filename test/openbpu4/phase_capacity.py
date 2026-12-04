#!/usr/bin/env python3
"""Reject a second warp's arrival after a one-participant phase is full."""
import argparse
from pathlib import Path
import re
import subprocess

import kernel as k


def program():
    p = k.Program()
    p.li(28, 0)
    p.li(4, 2)
    p.emit(k.START_WARP | 4 << 15)
    p.emit(k.csrrs(2, 0x00e, 0))  # THREAD_BASEID distinguishes the two warps.
    p.li(1, 1)
    p.li(3, 3)
    p.li(5, 0x10000000)
    branch = len(p.words)
    p.emit(0)
    p.emit(k.phase_expect(6, 0, 1), "expect")
    p.emit(k.phase_arrive(6, 0, 1), "first")
    p.emit(k.phase_bind(6, 0), "bind")
    p.emit(k.copy_panel(6, 5, 0), "copy")
    p.emit(k.phase_arrive(6, 1, 1))  # Release sibling while the bound copy runs.
    p.emit(k.phase_wait(6, 4, 0))  # Let the sibling issue before waiting for DMA.
    p.emit(k.wait_copy(6))
    p.emit(k.phase_test(6, 0, 0), "flipped")
    p.emit(k.phase_arrive(6, 3, 1))
    jump = len(p.words)
    p.emit(0)
    sibling = len(p.words)
    p.emit(k.phase_wait(6, 1, 0))
    p.emit(k.phase_arrive(6, 0, 1), "excess")
    p.emit(k.phase_arrive(6, 4, 1))
    p.emit(k.phase_wait(6, 3, 0))
    end = len(p.words)
    p.emit(k.END_WARP)
    p.finish()
    # bne x2, x0, sibling. The forward branch fits B-immediate bits 4:1,10:5.
    off = 4 * (sibling - branch)
    assert 0 < off < 2048
    p.words[branch] = (off >> 5) << 25 | 2 << 15 | 1 << 12 | ((off >> 1) & 15) << 8 | 0x63
    p.words[jump] = k.jal_ins(4 * (end - jump))
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p = program()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.hex").write_text("".join(f"{word:08x}\n" for word in p.words))
    with (out / "host.log").open("w") as host, (out / "backend.log").open("w") as backend:
        subprocess.run([args.simulator.resolve(), "+image=kernel.hex", "+trace_dma", "+trace_phases",
                        "+max_cycles=6000"], cwd=out, stdout=backend, stderr=host, check=True)
    trace = (out / "backend.log").read_text()
    if "OB4_KERNEL_PASS " not in trace:
        raise ValueError("missing program completion")
    done, = map(int, re.findall(r"^OB4_CREDIT cycle=(\d+) op=8 slot=0$", trace, re.MULTILINE))
    commits = {}
    for edge, pc, payload in re.findall(r"^OB4_WB cycle=\s*(\d+) pc=(\w+) .*? mask=ffffffff rd=\s*6 data=(\w+)",
                                        (out / "host.log").read_text(), re.MULTILINE):
        if int(pc, 16) in p.events:
            name = p.events[int(pc, 16)]
            if name in commits:
                raise ValueError(f"duplicate {name} writeback")
            commits[name] = (int(edge), int(payload, 16))
    edges = {name: edge for name, (edge, _) in commits.items()}
    if not edges["first"] < edges["excess"] < done < edges["flipped"]:
        raise ValueError(f"arrival and completion order: {edges}, credit {done}")
    for name, want in (("expect", 0), ("first", 0), ("bind", 0), ("copy", 0),
                       ("excess", 0xffffffff), ("flipped", 1)):
        for lane in range(32):
            word = (commits[name][1] >> (32*lane)) & 0xffffffff
            if word != want:
                raise ValueError(f"{name}: lane {lane} returned {word:08x}, expected {want:08x}")
    print(f"PASS second arrival rejected during bound DMA, credit at {done} flipped the phase")


if __name__ == "__main__":
    main()
