#!/usr/bin/env python3
"""Check the real LSU, Sv39 DTLB and device port with an active 32-lane warp."""
import argparse
from pathlib import Path
import re
import subprocess

from kernel import CSR_SIMTMASK, END_WARP, FENCE, START_WARP, Program, csrrw, imm, load_ins, r, store_ins


def image(out):
    program = Program()
    program.emit(imm(28, 0, 0))
    program.emit(START_WARP)
    program.emit(r(0x33, 3, 0, 0, funct7=0x60))  # lane ID
    program.emit(imm(3, 3, 1, 1))                 # halfword byte offset
    program.li(5, 0x3210)
    program.emit(r(0x33, 5, 5, 3))                # distinct store payload per lane

    # Sv39 root at 0x10000000. A 1 GiB leaf maps VA 0..0x3fffffff to
    # PA 0x40000000..0x7fffffff. The next leaf maps VA 0x40000000 to PA 0.
    program.li(1, 8)
    program.emit(imm(1, 1, 60, 1))
    program.li(2, 0x10000)
    program.emit(r(0x33, 1, 1, 2, 6))
    program.emit(csrrw(0, 0x180, 1))              # satp
    program.li(2, 0x20800)                        # mstatus.MPRV=1, MPP=S
    program.emit(csrrw(0, 0x300, 2))              # instruction fetch stays bare

    def store_load(label):
        program.emit(r(0x33, 4, 4, 3))
        program.emit(store_ins(1, 4, 5))
        program.emit(FENCE)
        program.emit(load_ins(1, 6, 4), label)

    program.li(4, 0x10002)
    store_load("translated_device")
    program.li(4, 0x50020002)
    store_load("translated_ram")
    program.emit(csrrw(0, 0x180, 0))
    # With translation off, the 39-bit request is truncated to a 32-bit PA.
    program.li(4, 5)
    program.emit(imm(4, 4, 30, 1))
    program.li(2, 0x10002)
    program.emit(r(0x33, 4, 4, 2))
    store_load("bare_device_alias")
    program.emit(END_WARP)
    program.finish()
    (out / "kernel.hex").write_text("".join(f"{word:08x}\n" for word in program.words))
    (out / "dram.hex").write_text("00000000100000c7\n00000000000000c7\n")
    return program.events


def records(log, name):
    for line in log.splitlines():
        if line.startswith("OB4_" + name + " "):
            yield dict(re.findall(r"(\w+)=\s*([0-9a-fA-F]+)", line))


def check(backend, host, events):
    actual = [(int(f["vm"]), int(f["cmd"]), int(f["addr"], 16), int(f["size"]),
               int(f["mask"], 16)) for f in records(backend, "LSU_REQ")]
    expected = []
    for vm, base, lanes in ((1, 0x10002, 1), (1, 0x50020002, 32), (0, 0x140010002, 1)):
        for cmd in (1, 0):
            for lane in range(lanes):
                addr = base + lane * 2
                expected.append((vm, cmd, addr, 1, 3 << (addr & 7)))
    if actual != expected:
        raise ValueError(f"wrong LSU request sequence (vm, cmd, VA, size, mask): {actual}")

    device = [(int(f["cmd"]), int(f["addr"], 16), int(f["mask"], 16))
              for f in records(backend, "MMIO")]
    # The host device port uses a one-hot starting byte for reads and byte enables for writes.
    if device != [(1, 0x40010002, 0x0c), (0, 0x40010002, 0x04)] * 2:
        raise ValueError(f"wrong accepted device transactions: {device}")

    observed = {label: [] for label in events.values()}
    for f in records(host, "WB"):
        label = events.get(int(f["pc"], 16))
        if label:
            observed[label].append((int(f["mask"], 16), int(f["data"], 16)))
    for label, commits in observed.items():
        values = ([0x3210 + 2 * lane for lane in range(32)] if label == "translated_ram"
                  else [0xffff9654] * 32)
        if commits != [(0xffffffff, sum(value << (32 * lane) for lane, value in enumerate(values)))]:
            raise ValueError(f"incorrect halfword load writeback for {label}: {commits}")
    if len(list(records(backend, "KERNEL_PASS"))) != 1:
        raise ValueError("kernel did not reach its success path")
    print("PASS Sv39 device and bare physical alias: one SH/LH each at PA 0x40010002; "
          "translated RAM: 32 narrow stores and reads with exact lane writebacks")


def mixed_lanes(out):
    # Lane 1 terminates this warp access on the device port. The lane 2 RAM
    # store shares a doubleword with lane 0 but must never reach memory.
    program = Program()
    program.emit(START_WARP)
    program.li(4, 7)
    program.emit(csrrw(0, CSR_SIMTMASK, 4))
    program.emit(r(0x33, 1, 0, 0, funct7=0x60))
    program.emit(imm(2, 1, 1, 1))
    program.li(4, 0x10020000)
    program.emit(r(0x33, 4, 4, 2))
    program.emit(imm(2, 1, 1, 4))  # lane XOR 1
    program.emit(imm(2, 2, 1, 3))  # 1 only for lane 1
    program.emit(r(0x33, 2, 0, 2, funct7=0x20))
    program.li(3, 0x2fff0000)
    program.emit(r(0x33, 3, 3, 2, funct3=7))
    program.emit(r(0x33, 4, 4, 3))
    program.li(5, 0x3476)
    program.emit(store_ins(1, 4, 5))
    program.emit(END_WARP)
    program.finish()
    (out / "kernel.hex").write_text("".join(f"{word:08x}\n" for word in program.words))


def run(simulator, directory, *args):
    with (directory / "backend.log").open("w") as backend, (directory / "host.log").open("w") as host:
        subprocess.run([simulator, "+image=kernel.hex", "+trace_lsu", "+test_mmio",
                        "+max_cycles=8000", *args], cwd=directory,
                       stdout=backend, stderr=host, check=True)
    return (directory / "backend.log").read_text(), (directory / "host.log").read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    events = image(args.out)
    simulator = args.simulator.resolve()
    backend, host = run(simulator, args.out, "+dram=dram.hex")
    check(backend, host, events)

    mixed_dir = args.out / "mixed"
    mixed_dir.mkdir(exist_ok=True)
    mixed_lanes(mixed_dir)
    backend, _ = run(simulator, mixed_dir)
    requests = [(int(f["cmd"]), int(f["addr"], 16), int(f["size"]), int(f["mask"], 16))
                for f in records(backend, "LSU_REQ")]
    if requests != [(1, 0x10020000, 1, 0x03), (1, 0x40010002, 1, 0x0c)]:
        raise ValueError(f"mixed RAM/device LSU requests: {requests}")
    ram = [(int(f["addr"], 16), int(f["mask"], 16)) for f in records(backend, "DRAM_WRITE")]
    device = [(int(f["addr"], 16), int(f["mask"], 16)) for f in records(backend, "MMIO")]
    if ram != [(0x10020000, 0x03)] or device != [(0x40010002, 0x0c)]:
        raise ValueError(f"mixed RAM/device writes: {ram}, {device}")
    if len(list(records(backend, "KERNEL_PASS"))) != 1:
        raise ValueError("mixed-lane kernel did not finish")
    print("PASS mixed-device ordering: lane 0 wrote RAM, lane 1 wrote the device, lane 2 issued no request")


if __name__ == "__main__":
    main()
