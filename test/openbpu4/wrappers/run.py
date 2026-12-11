#!/usr/bin/env python3
"""Compile a public-header fixture and check all 32 lanes on the integrated core."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[2] / "integration/openbpu4"
RESULT = 0x10020000


def run(sim, fixture, out):
    out.mkdir(parents=True, exist_ok=True)
    cross = os.environ.get("CROSS_COMPILE", "riscv64-unknown-elf-")
    subprocess.run([cross + "gcc", "-march=rv64imafd_zicsr", "-mabi=lp64d", "-mcmodel=medany",
                    "-mno-relax", "-msmall-data-limit=0", "-O2", "-nostdlib", "-I", KIT / "include",
                    "-T", HERE / "wrapper.ld", HERE / "start.S", fixture, "-o", "wrapper.elf"],
                   cwd=out, check=True)
    subprocess.run([cross + "objcopy", "-O", "binary", "-j", ".text", "-j", ".pass",
                    "wrapper.elf", "wrapper.bin"], cwd=out, check=True)
    subprocess.run([cross + "objcopy", "-O", "binary", "-j", ".data",
                    "wrapper.elf", "wrapper.data"], cwd=out, check=True)
    # wrapper.ld places constants and initialized globals at 0x1003c000.
    data = (out / "wrapper.data").read_bytes()
    if len(data) > 0x4000:
        raise ValueError("wrapper constants exceed testbench DRAM")
    data += bytes(-len(data) % 8)
    (out / "dram.hex").write_text("@7800\n" + "".join(
        f"{word:016x}\n" for word, in struct.iter_unpack("<Q", data)))
    code = (out / "wrapper.bin").read_bytes()
    if not 0x4000 < len(code) <= 0x5000:
        raise ValueError("unexpected code layout")
    (out / "wrapper.hex").write_text("".join(f"{w:08x}\n" for w, in
                                             struct.iter_unpack("<I", code.ljust(32768, b"\0"))))
    with (out / "backend.log").open("w") as backend, (out / "host.log").open("w") as host:
        subprocess.run([sim, "+image=wrapper.hex", "+dram=dram.hex", "+trace_dma", "+trace_phases"],
                       cwd=out, stdout=backend, stderr=host, check=True)
    trace = (out / "backend.log").read_text()
    if "OB4_KERNEL_PASS " not in trace:
        raise ValueError("CTA did not finish")
    if "OB4_CPSTART " in trace:
        raise ValueError("unexpected DMA launch")
    observed = {}
    for addr, mask, data in re.findall(r"OB4_DRAM_WRITE cycle=\s*\d+ addr=(\w+) mask=(\w+) data=(\w+)", trace):
        base = (int(addr, 16) & ~7) - RESULT
        for i in range(8):
            offset = base + i
            if 0 <= offset < 128 and int(mask, 16) & (1 << i):
                if offset in observed:
                    raise ValueError(f"duplicate result byte {offset}")
                observed[offset] = (int(data, 16) >> (8*i)) & 255
    if len(observed) != 128:
        raise ValueError(f"received {len(observed)} of 128 result bytes")
    for lane in range(32):
        failures = int.from_bytes(bytes(observed[4*lane+i] for i in range(4)), "little")
        if failures:
            raise ValueError(f"{fixture.stem}: lane {lane} failed checks {failures:#x}")
    print(f"PASS {fixture.stem}: all 32 lanes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim", type=Path, help="integrated Vkernel_tb binary")
    parser.add_argument("fixture", type=Path, help="C fixture defining check_wrappers")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.sim.resolve(), args.fixture.resolve(), args.out.resolve())
