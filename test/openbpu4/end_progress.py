#!/usr/bin/env python3
"""Run full-core END progress and final CTA drain regressions on a built Vkernel_tb."""
import argparse
from pathlib import Path
import re
import subprocess

import kernel as k
from check_kernel import require


def beq(rs1, rs2, offset):
    assert -4096 <= offset < 4096 and offset % 4 == 0
    return (((offset >> 12) & 1) << 31 | ((offset >> 5) & 63) << 25 |
            rs2 << 20 | rs1 << 15 | ((offset >> 1) & 15) << 8 |
            ((offset >> 11) & 1) << 7 | 0x63)


def parked_peer():
    p = k.Program()
    p.li(28, 0)
    p.li(4, 3)
    p.emit(k.START_WARP | 4 << 15)
    p.emit(k.csrrs(2, 0x00e, 0))  # THREAD_BASEID = 0, 32, 64
    p.li(3, 32)
    p.li(5, 1)
    dispatch = len(p.words)
    p.words.extend([0, 0])

    # Warp 2 must acquire the shared CSR unit after warp 1 has reached END.
    p.words.extend([k.imm(9, 9, 1)] * 100)
    p.emit(k.csrrs(10, 0x00e, 0))
    p.emit(k.phase_arrive(6, 0, 5))
    producer_jump = len(p.words)
    p.emit(0)

    early = len(p.words)
    p.words.extend([k.imm(10, 10, 1)] * 25)
    early_jump = len(p.words)
    p.emit(0)

    waiter = len(p.words)
    p.emit(k.phase_wait(7, 0, 0))
    end = len(p.words)
    p.emit(k.END_WARP)
    p.finish()
    p.words[dispatch] = beq(2, 0, 4 * (waiter - dispatch))
    p.words[dispatch + 1] = beq(2, 3, 4 * (early - dispatch - 1))
    for jump in (producer_jump, early_jump):
        p.words[jump] = k.jal_ins(4 * (end - jump))
    return p


def final_drain():
    p = k.Program()
    p.li(28, 0)
    p.emit(k.START_WARP)
    p.li(1, 0x10000000)
    p.emit(k.copy_panel(6, 1, 0))
    p.emit(k.END_WARP)
    p.finish()
    return p


def cycles(trace, event, fields=""):
    return [int(c) for c in re.findall(r"^OB4_" + event + r" cycle=\s*(\d+)\b" + fields,
                                       trace, re.MULTILINE)]


def only(trace, event, fields=""):
    hits = cycles(trace, event, fields)
    require(len(hits) == 1, f"expected one {event}{fields}, got cycles {hits}")
    return hits[0]


def check_parked(trace):
    require(len(cycles(trace, "CTA_BEGIN")) == 3, "expected three allocated warps")
    wait = only(trace, "WAIT", r" warp=0 parked=1")
    wake = only(trace, "WAKE", r" warp=0")
    csr = only(trace, "WB", r" pc=\w+ insn=00e02573 warp=2")
    end = [only(trace, "WB", rf" pc=\w+ insn={k.END_WARP:08x} warp={w}") for w in range(3)]
    release = only(trace, "CTA_END")
    # The older CSR may reach WBU on the same edge that ARRIVE wakes the waiter.
    require(wait < end[1] < csr <= wake < end[0], f"park/END/producer/wake ordering: {wait}, {end}, {csr}, {wake}")
    # The CSR handshake releases the CTA, then its WBU trace appears one edge later.
    require(release + 1 == max(end), f"CTA release {release} and END writebacks {end}")
    print(f"PASS parked peer: WAIT {wait}, intermediate END {end[1]}, producer CSR {csr}, "
          f"wake {wake}, CTA release {release}")


def check_drain(trace):
    start = only(trace, "CPSTART")
    done = only(trace, "CPDONE")
    release = only(trace, "CTA_END")
    end = only(trace, "WB", rf" pc=\w+ insn={k.END_WARP:08x} warp=0")
    require(start < done < release <= end, f"copy/CTA release/END ordering: {start}, {done}, {release}, {end}")
    print(f"PASS final drain: copy started {start}, final line {done}, CTA release {release}, END WB {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, program, check in (("final-drain", final_drain, check_drain),
                                 ("parked-peer", parked_peer, check_parked)):
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        image = directory / "kernel.hex"
        image.write_text("".join(f"{word:08x}\n" for word in program().words))
        host = directory / "host.log"
        backend = directory / "backend.log"
        with host.open("w") as err, backend.open("w") as out:
            run = subprocess.run([str(args.simulator.resolve()), f"+image={image}", "+max_cycles=6000",
                                  "+trace_phases", "+trace_dma"], stdout=out, stderr=err)
        require(run.returncode == 0, f"{name} returned {run.returncode}: {backend.read_text()[-500:]}")
        trace = host.read_text() + "\n" + backend.read_text()
        only(trace, "KERNEL_PASS")
        check(trace)


if __name__ == "__main__":
    main()
