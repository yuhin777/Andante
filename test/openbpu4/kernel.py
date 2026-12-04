#!/usr/bin/env python3
"""Assemble the two bare-metal OpenBPU programs, without a cross toolchain."""
import argparse
import json
from pathlib import Path
import struct

BASE = 0x80000000
PASS = 0x4000
FAIL = 0x5000
START_WARP = 0x00C0007B
END_WARP = 0x00E0007B


def r(opcode, rd, rs1, rs2, funct3=0, funct7=0):
    return funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode


def imm(rd, rs1, value, funct3=0):
    return (value & 0xfff) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | 0x13


def st_scratch(address, data, status):
    return r(0x5b, status, address, data, 0)


def mma_bf16(a_base, b_base, status):
    return r(0x5b, status, a_base, b_base, 1)


def wait_mma(status):
    return r(0x5b, status, 0, 0, 2)


def read_tmem(column, rd):
    return r(0x5b, rd, column, 0, 3)


class Program:
    def __init__(self):
        self.words = []
        self.events = {}

    def emit(self, word, event=None):
        if event is not None:
            self.events[len(self.words) * 4 + BASE] = event
        self.words.append(word)

    def li(self, rd, value):
        upper = (value + 0x800) >> 12
        low = value - (upper << 12)
        if upper:
            self.emit((upper & 0xfffff) << 12 | rd << 7 | 0x37)
        if low or not upper:
            self.emit(imm(rd, rd if upper else 0, low))

    def repeat_half(self, rd, bits):
        self.li(rd, bits)
        for shift in (16, 32):
            self.emit(imm(30, rd, shift, 1))        # slli
            self.emit(r(0x33, rd, rd, 30, 6))       # or

    def legacy(self):
        # MAT4X4 computes four half-precision 1*1 products per output.
        self.repeat_half(8, 0x3c00)
        self.emit(r(0x53, 1, 8, 0, funct7=0x79))   # fmv.d.x f1,x8
        self.emit(r(0x53, 2, 0, 0, funct7=0x79))
        self.emit(2 << 27 | r(0x2b, 3, 1, 1), "mat4x4")
        self.emit(r(0x53, 9, 3, 0, funct7=0x71))   # fmv.x.d x9,f3
        self.repeat_half(8, 0x4400)
        self.emit(r(0x33, 9, 9, 8, 4))             # xor actual,expected
        self.emit(r(0x33, 28, 0, 9, 3))            # sltu x28,x0,difference

    def finish(self):
        # Only the actual MAT register value determines the indirect destination.
        self.emit(imm(28, 28, 12, 1))
        self.li(29, BASE + PASS)
        # RV64 LUI sign extends bit 31. NutCore boots at VA 0x0080000000.
        self.emit(imm(29, 29, 32, 1))
        self.emit(imm(29, 29, 32, 5))
        self.emit(r(0x33, 29, 29, 28))
        self.emit(29 << 15 | 0x67)                 # jalr x0,x29,0
        assert len(self.words) * 4 < PASS
        self.words.extend([0x6f] * (PASS // 4 - len(self.words)))  # jal x0,0
        self.words.extend([0x13] * ((FAIL + 512 - PASS) // 4))

    def operand(self, base, lines, is_b):
        # x1=TID, x2=TID/8, x3=2*(TID%8). Each warp fills one 128B line.
        self.li(4, 0x4000 if is_b else 0x3f80)
        self.emit(imm(5, 3, 0) if is_b else imm(5, 3, 1, 1))
        self.emit(r(0x33, 5, 5, 4))
        self.emit(imm(16, 2, 0))
        if is_b:
            # Only K=0,1 encode the column. Negating B[1] cancels its
            # row*column product, keeping all 2048 final values distinct.
            self.emit(imm(14, 3, 1, 3))            # sltiu x14,x3,1
            self.emit(r(0x33, 14, 0, 14, funct7=0x20))
            self.emit(imm(19, 14, 31, 1))          # high BF16 sign bit
        self.li(10, base)
        for line in range(lines):
            if is_b:
                self.emit(r(0x33, 15, 16, 14, 7))
                self.emit(r(0x33, 15, 15, 5))
            else:
                self.emit(r(0x33, 15, 16, 5))
            self.emit(imm(6, 15, 1 if is_b else 2))
            self.emit(imm(6, 6, 16, 1))
            self.emit(r(0x33, 7, 6, 15, 6))
            if is_b:
                self.emit(r(0x33, 7, 7, 19, 6))
            self.emit(st_scratch(10, 7, 20), "store")
            if line + 1 < lines:
                self.emit(imm(10, 10, 128))
                self.emit(imm(16, 16, 4))

    def tile(self):
        self.emit(START_WARP, "start")
        self.emit(r(0x33, 1, 0, 0, funct7=0x60), "tid")
        self.emit(imm(2, 1, 3, 5))
        self.emit(imm(3, 1, 7, 7))
        self.emit(imm(3, 3, 1, 1))
        self.operand(0, 8, is_b=False)
        self.operand(1024, 16, is_b=True)
        self.li(10, 1024)
        self.emit(mma_bf16(0, 10, 20), "launch")
        self.emit(imm(18, 1, 73), "independent")
        self.emit(wait_mma(20), "wait")
        # A nested START must preserve the resident warp and its completed D tile.
        self.emit(START_WARP, "nested_start")
        for column in range(64):
            self.emit(imm(11, 0, column))
            self.emit(read_tmem(11, 12), f"column{column}")
            self.emit(imm(13, 12, 0), f"copy{column}")
        # Submit twice with no wait in between. END must drain the final launch.
        self.emit(mma_bf16(0, 10, 20), "launch2")
        self.emit(mma_bf16(0, 10, 21), "launch3")
        self.emit(END_WARP, "end")
        self.emit(START_WARP, "start2")
        self.emit(wait_mma(20), "fresh_wait")
        self.emit(read_tmem(0, 12), "fresh_read")
        self.emit(END_WARP, "end2")


def fp32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def result(row, column):
    # Every term is dyadic and the complete sum fits FP32 exactly.
    def b(k):
        mantissa = 128 + k + (column if k < 2 else 0)
        return -mantissa if k == 1 else mantissa

    return fp32(sum((128 + row + 2*k) * b(k) for k in range(16)) / 8192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "integrated"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    program = Program()
    program.legacy()
    if args.mode == "integrated":
        program.tile()
    program.finish()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "kernel.hex").write_text("".join(f"{w:08x}\n" for w in program.words))
    (args.out / "events.json").write_text(json.dumps(program.events, indent=2) + "\n")


if __name__ == "__main__":
    main()
