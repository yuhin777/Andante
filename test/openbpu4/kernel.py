#!/usr/bin/env python3
"""Assemble bare-metal OpenBPU regression programs, without a cross toolchain."""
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


def mma(a_base, b_base, status):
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

    def operand(self, base, lines, is_b, panel=0):
        # x1=TID, x2=TID/8, x3=2*(TID%8). Each warp fills one 128B line.
        self.li(4, 0x4000 + 0x80*panel if is_b else 0x3f80 + 8*panel)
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

    def start_tile(self):
        self.emit(START_WARP, "start")
        self.emit(r(0x33, 1, 0, 0, funct7=0x60), "tid")
        self.emit(imm(2, 1, 3, 5))
        self.emit(imm(3, 1, 7, 7))
        self.emit(imm(3, 3, 1, 1))

    def tile(self):
        self.start_tile()
        self.operand(0, 8, is_b=False)
        self.operand(1024, 16, is_b=True)
        self.li(10, 1024)
        self.emit(mma(0, 10, 20), "launch")
        self.emit(imm(18, 1, 73), "independent")
        self.emit(wait_mma(20), "wait")
        # A nested START must preserve the resident warp and its completed D tile.
        self.emit(START_WARP, "nested_start")
        for column in range(64):
            self.emit(imm(11, 0, column))
            self.emit(read_tmem(11, 12), f"column{column}")
            self.emit(imm(13, 12, 0), f"copy{column}")
        # Submit twice with no wait in between. END must drain the final launch.
        self.emit(mma(0, 10, 20), "launch2")
        self.emit(mma(0, 10, 21), "launch3")
        self.emit(END_WARP, "end")
        self.emit(START_WARP, "start2")
        self.emit(wait_mma(20), "fresh_wait")
        self.emit(read_tmem(0, 12), "fresh_read")
        self.emit(END_WARP, "end2")


    def read_tile(self, name, base=0):
        for column in range(64):
            self.emit(imm(11, 0, base + column))
            self.emit(read_tmem(11, 12), f"{name}_column{column}")
            self.emit(imm(13, 12, 0), f"{name}_copy{column}")

    def stage_panels(self):
        self.start_tile()
        self.operand(0, 8, is_b=False)
        self.operand(1024, 16, is_b=True)
        self.operand(3072, 8, is_b=False, panel=1)
        self.operand(4096, 16, is_b=True, panel=1)

    def cross_k(self, queued):
        self.stage_panels()
        self.li(22, 1024)
        self.li(23, 3072)
        self.li(24, 4096 | (1 << 31))
        self.emit(mma(0, 22, 20), "first")
        if not queued:
            self.emit(wait_mma(20), "first_wait")
        self.emit(mma(23, 24, 21), "accumulate")
        self.emit(wait_mma(20), "sum_wait")
        self.read_tile("sum")
        # Clear the mode bit and overwrite the live, nonzero destination.
        if queued:
            self.li(25, 4096)
            self.emit(mma(0, 22, 20), "probe_first")
            self.emit(mma(23, 24, 21), "probe_second")
            self.emit(mma(23, 25, 20), "overwrite")
        else:
            self.li(24, 4096)
            self.emit(mma(23, 24, 21), "overwrite")
        self.emit(wait_mma(20), "overwrite_wait")
        self.read_tile("overwrite")
        self.emit(END_WARP, "end")

    def d_base(self):
        self.stage_panels()
        self.li(22, 1024)
        self.li(23, 4096)
        self.li(24, (1 << 31) | 4096)
        self.li(25, 4 << 16)
        self.li(26, (448 << 16) | 3072)
        self.emit(mma(25, 22, 20), "low_first")
        self.emit(mma(26, 23, 21), "high_first")
        self.emit(wait_mma(20), "placement_wait")
        self.read_tile("low_initial", 4)
        self.read_tile("high_initial", 448)

        # D=8 overlaps 60 initialized columns but needs four unwritten columns.
        for label, packed_a, b_reg in (
            ("partial", 8 << 16, 24), ("alignment", 3 << 16, 22),
            ("overflow", 452 << 16, 22), ("reserved", 1 << 25, 22)
        ):
            self.li(10, packed_a)
            self.emit(mma(10, b_reg, 20), f"invalid_{label}")
        for column in (3, 68, 447, 512):
            self.li(11, column)
            self.emit(read_tmem(11, 12), f"invalid_read{column}")

        # The low tile gains the second product, the high tile doubles it.
        self.li(25, (4 << 16) | 3072)
        self.emit(mma(25, 24, 20), "low_acc")
        self.emit(mma(26, 24, 21), "high_acc")
        self.emit(wait_mma(20), "accum_wait")
        self.read_tile("high_final", 448)
        self.read_tile("low_final", 4)
        self.emit(END_WARP, "end")

    def window(self):
        self.start_tile()
        # Raw words vary across both dimensions; no floating conversion occurs.
        self.emit(imm(2, 1, 11, 1))
        self.emit(r(0x33, 2, 2, 1, 6))
        self.li(10, 495)
        self.li(14, 496)
        self.li(15, 497)
        self.li(16, 16)
        for slot in range(16):
            self.li(11, slot)
            self.li(4, 0x9a020000 + slot*0x10100)
            self.emit(r(0x33, 5, 4, 2, 4))
            self.emit(r(0x5b, 20, 11, 5, 4), f"set{slot}")
            if slot == 14:
                self.emit(r(0x5b, 20, 10, 0, 7), "invalid_incomplete_store")
        self.emit(r(0x5b, 20, 16, 5, 4), "invalid_set")
        self.emit(r(0x5b, 20, 1, 5, 4), "invalid_divergent_set")
        self.emit(r(0x5b, 20, 15, 0, 7), "invalid_range_store")
        self.emit(r(0x5b, 20, 1, 0, 7), "invalid_divergent_store")
        self.emit(r(0x5b, 20, 10, 0, 7), "store_window")
        self.emit(r(0x5b, 20, 15, 0, 6), "invalid_range_load")
        self.emit(r(0x5b, 12, 0, 0, 5), "invalid_cleared_get")
        self.emit(r(0x5b, 20, 10, 0, 6), "load_window")
        for slot in range(16):
            self.li(11, slot)
            self.emit(r(0x5b, 12, 11, 0, 5), f"get{slot}")
            self.emit(imm(13, 12, 0), f"get_copy{slot}")
        self.emit(imm(17, 1, 15, 7))
        self.emit(r(0x5b, 12, 17, 0, 5), "get_divergent")
        self.emit(r(0x5b, 12, 1, 0, 5), "get_mixed_range")
        # Compare the same words and dependency copies using legacy scalar READ.
        for slot in range(16):
            self.li(11, 495 + slot)
            self.emit(read_tmem(11, 12), f"scalar{slot}")
            self.emit(imm(13, 12, 0), f"scalar_copy{slot}")
        self.emit(r(0x5b, 20, 14, 0, 6), "load_shifted")
        for slot in range(16):
            self.li(11, slot)
            self.emit(r(0x5b, 12, 11, 0, 5), f"shifted{slot}")
        self.emit(r(0x5b, 20, 1, 0, 6), "invalid_divergent_load")
        self.emit(r(0x5b, 12, 0, 0, 5), "invalid_divergent_clear")
        self.emit(r(0x5b, 20, 10, 0, 6), "load_before_release")
        self.emit(END_WARP, "end")
        self.emit(START_WARP, "start2")
        self.emit(r(0x5b, 12, 0, 0, 5), "invalid_fresh_get")
        self.li(10, 495)
        self.emit(r(0x5b, 20, 10, 0, 7), "invalid_fresh_store")
        self.emit(r(0x5b, 20, 10, 0, 6), "fresh_load")
        for slot in range(16):
            self.li(11, slot)
            self.emit(r(0x5b, 12, 11, 0, 5), f"invalid_fresh_slot{slot}")
        self.emit(END_WARP, "end2")

    def mx_panel(self, panel, is_b):
        from mxfp4 import line_seed

        base = 3072*panel + (1024 if is_b else 0)
        self.li(10, base)
        for line in range(16 if is_b else 8):
            self.li(4, line_seed(panel, is_b, line))
            self.emit(r(0x33, 5, 8, 4, 4))
            self.emit(st_scratch(10, 5, 20), "store")
            self.emit(imm(10, 10, 128))

    def mxfp4(self):
        from mxfp4 import D_BASE, SCALE_A, SCALE_B, SCALE_WINDOW

        self.start_tile()
        self.emit(imm(8, 1, 5, 1))
        self.emit(r(0x33, 8, 8, 1, 6))
        for shift in (13, 24):
            self.emit(imm(9, 1, shift, 1))
            self.emit(r(0x33, 8, 8, 9, 6))
        for panel in (0, 1):
            for is_b in (False, True):
                self.mx_panel(panel, is_b)
        a = (D_BASE << 16) | ((SCALE_A & 127) << 25)
        b = (1 << 30) | ((SCALE_A >> 7) << 25) | (SCALE_B << 16)
        self.li(22, a)
        self.li(23, b | 1024)
        self.emit(mma(22, 23, 20), "invalid_missing_scales")
        self.emit(imm(6, 1, 3, 7))
        self.emit(imm(7, 1, 2, 5))
        self.emit(imm(7, 7, 3, 7))
        for slot in range(16):
            column = SCALE_WINDOW + slot
            kind = {SCALE_A: 0, SCALE_B: 1, SCALE_B+1: 2}.get(column)
            if kind is None:
                self.li(9, 0x8383)
            else:
                self.emit(imm(4, 6, 124 + kind))
                self.emit(imm(5, 7, 129 - kind))
                self.emit(imm(5, 5, 8, 1))
                self.emit(r(0x33, 9, 5, 4, 6))
            self.li(11, slot)
            self.emit(r(0x5b, 20, 11, 9, 4), f"set{slot}")
        self.li(11, SCALE_WINDOW)
        self.emit(r(0x5b, 20, 11, 0, 7), "write_scales")
        # D=320 intersects the stored scale cells. B=335 has only one written scale column.
        self.li(10, (320 << 16) | ((SCALE_A & 127) << 25))
        self.emit(mma(10, 23, 20), "invalid_intersect")
        self.li(10, (b & ~(511 << 16)) | (335 << 16) | 1024)
        self.emit(mma(22, 10, 20), "invalid_missing_b_half")
        self.li(10, b | (1 << 27) | 1024)
        self.emit(mma(22, 10, 20), "invalid_reserved_mx")
        self.emit(mma(22, 23, 20), "mx_first")
        self.emit(wait_mma(20), "mx_first_wait")
        self.read_tile("mx_partial", D_BASE)
        self.li(22, a | 3072)
        self.li(23, b | (1 << 31) | 4096)
        self.emit(mma(22, 23, 20), "mx_acc")
        self.emit(wait_mma(20), "mx_acc_wait")
        self.read_tile("mx_final", D_BASE)
        self.emit(END_WARP, "end")

    def attention_arithmetic(self):
        self.start_tile()
        extrema = [(0x41880000, 0xff800000), (0xbf400000, 0xc0400000),
                   (0, 0x80000000), (0x80000000, 0),
                   (0xffc12345, 0x3fa00000), (0x3fa00000, 0x7fc00000),
                   (0x7fa00000, 0xffc12345)]
        subtract = [(0x3e87c3b6, 0x3f624630), (0x3f624630, 0x3e87c3b6),
                    (0xbe87c3b6, 0xbf624630), (0x3e3504f3, 0x3f624630)]
        for op, operands, funct3, funct7 in [
                ("min", extrema, 0, 0x14), ("max", extrema, 1, 0x14),
                ("sub", subtract, 0, 0x04),
                ("cancelrne", [(0x3f800000, 0x3f800000)], 0, 0x04),
                ("cancelrdn", [(0x3f800000, 0x3f800000)], 2, 0x04)]:
            for i, (a, b) in enumerate(operands):
                for reg, bits in [(1, a), (2, b)]:
                    self.li(11, bits)
                    self.emit(r(0x53, reg, 11, 0, funct7=0x78))  # fmv.w.x
                name = f"attention_{op}_{i}"
                self.emit(r(0x53, 3, 1, 2, funct3, funct7))
                self.emit(r(0x53, 12, 3, 0, funct7=0x70), name)
                self.emit(imm(13, 12, 0), name + "_copy")
        self.emit(END_WARP, "end")

    def fma_zero(self):
        self.start_tile()
        # Keep a known normal product in the multiply pipeline before each test.
        for freg, bits in [(1, 0x40000000), (2, 0x40400000), (3, 0x3f000000),
                           (4, 0), (5, 0x80000000), (9, 0x7f800000)]:
            self.li(11, bits)
            self.emit(r(0x53, freg, 11, 0, funct7=0x78))  # fmv.w.x
        self.emit(imm(11, 1, 1, 7))
        self.emit(imm(11, 11, 30, 1))
        self.emit(r(0x53, 8, 11, 0, funct7=0x78))        # odd lanes hold 2.0
        cases = [(4, 2, "fma_zero_a"), (1, 5, "fma_zero_b"), (8, 2, "fma_mixed"),
                 (4, 9, "fma_zero_infinity")]
        for a, b, name in cases:
            self.emit(r(0x53, 6, 1, 2, 0, 0x08))          # fmul.s 2.0 * 3.0
            self.emit((3 << 27) | r(0x43, 7, a, b))      # fmadd.s a,b,0.5
            self.emit(r(0x53, 12, 7, 0, funct7=0x70), name)
            self.emit(imm(13, 12, 0), name + "_copy")
        self.emit(END_WARP, "end")


    def panel_copy(self):
        from panel_dma import LOCAL, SOURCES

        self.start_tile()
        for reg, address in zip((22, 23, 24), SOURCES):
            self.li(reg, address)
        self.li(25, LOCAL[1])
        self.li(26, 1024)
        self.li(27, (1 << 31) | (LOCAL[1] + 1024))
        self.li(19, (1 << 31) | 1024)
        self.emit(r(0x5b, 20, 22, 0, 0, 1), "copy_first")
        self.emit(r(0x5b, 20, 0, 0, 1, 1), "copied_first")
        self.emit(r(0x5b, 20, 23, 25, 0, 1), "copy_second")
        self.emit(mma(0, 26, 21), "panel_first")
        self.emit(r(0x5b, 20, 0, 0, 1, 1), "copied_second")
        self.emit(r(0x5b, 20, 24, 0, 0, 1), "copy_third")
        self.emit(mma(25, 27, 21), "panel_second")
        self.emit(r(0x5b, 20, 0, 0, 1, 1), "copied_third")
        self.emit(mma(0, 19, 21), "panel_third")
        self.emit(wait_mma(20), "panel_wait")
        self.read_tile("dma_sum")

        self.li(11, SOURCES[0] + 8)
        self.emit(r(0x5b, 20, 11, 0, 0, 1), "invalid_global_align")
        self.li(11, 4)
        self.emit(r(0x5b, 20, 22, 11, 0, 1), "invalid_local_align")
        self.li(11, 64000)
        self.emit(r(0x5b, 20, 22, 11, 0, 1), "invalid_local_bounds")
        self.emit(r(0x5b, 20, 22, 25, 0, 1), "copy_probe_first")
        self.emit(r(0x5b, 20, 23, 0, 0, 1), "copy_probe_second")
        self.emit(END_WARP, "end")
        self.emit(START_WARP, "start2")
        self.emit(r(0x5b, 20, 0, 0, 1, 1), "fresh_copy_wait")
        self.emit(read_tmem(0, 12), "fresh_read")
        self.emit(END_WARP, "end2")

    def cta_barrier(self):
        from panel_dma import SOURCES

        self.li(4, 4)
        self.emit(START_WARP | (4 << 15), "start_four")
        self.emit(r(0x33, 1, 0, 0, funct7=0x60), "lane_tid")
        self.emit((0x00e << 20) | (2 << 12) | (2 << 7) | 0x73, "thread_base")
        self.emit(r(0x33, 1, 1, 2), "cta_tid")
        self.emit(imm(2, 1, 5, 5))               # warp index in CTA
        self.emit(imm(3, 1, 1000))
        self.emit(r(0x5b, 20, 0, 3, 4), "private_set")
        self.li(4, 4)
        self.li(5, 2)
        self.li(8, SOURCES[0])
        self.li(9, 1024)

        # Emit uniform branches. All lanes in one warp have the same CTA warp
        # index, and TEST broadcasts one result to the participating warp.
        targets = {}
        branches = []
        def branch(rs1, rs2, funct3, label):
            branches.append((len(self.words), rs1, rs2, funct3, label))
            self.emit(0)
        def mark(label):
            targets[label] = len(self.words)

        branch(2, 0, 1, "all_arrive")
        self.emit(r(0x5b, 20, 0, 5, 2, 1), "expect_pair")
        mark("all_arrive")
        self.emit(r(0x5b, 6, 0, 4, 3, 1), "arrive_pair")
        branch(2, 0, 1, "poll_pair")
        self.emit(imm(7, 0, 0))
        for _ in range(64):
            self.emit(imm(7, 7, 1))
        self.emit(r(0x5b, 20, 0, 0, 4, 1), "bind_copy")
        self.emit(r(0x5b, 20, 8, 0, 0, 1), "bound_copy")
        self.emit(r(0x5b, 20, 0, 0, 1, 1), "copy_wait")
        self.emit(r(0x5b, 20, 0, 0, 4, 1), "bind_mma")
        self.emit(mma(0, 9, 21), "bound_mma")
        mark("poll_pair")
        self.emit(r(0x5b, 7, 0, 6, 5, 1), "test_pair")
        branch(7, 0, 0, "poll_pair")
        self.emit(r(0x5b, 12, 0, 0, 5), "private_before")
        self.read_tile("barrier_d")

        branch(2, 0, 1, "all_rearm")
        self.emit(r(0x5b, 20, 0, 0, 6), "producer_load")
        mark("all_rearm")
        self.emit(r(0x5b, 6, 0, 4, 3, 1), "arrive_again")
        mark("poll_again")
        self.emit(r(0x5b, 7, 0, 6, 5, 1), "test_again")
        branch(7, 0, 0, "poll_again")
        self.emit(r(0x5b, 12, 0, 0, 5), "private_after")
        self.emit(END_WARP, "end_four")
        self.emit(START_WARP, "fresh_start")
        self.emit(r(0x5b, 7, 0, 0, 5, 1), "fresh_phase")
        self.emit(r(0x5b, 12, 0, 0, 5), "fresh_slot")
        self.emit(read_tmem(0, 12), "fresh_tile")
        self.emit(END_WARP, "fresh_end")
        for pc, rs1, rs2, funct3, label in branches:
            offset = (targets[label] - pc) * 4
            assert -4096 <= offset < 4096 and offset % 2 == 0
            self.words[pc] = (((offset >> 12) & 1) << 31 | ((offset >> 5) & 63) << 25 |
                              rs2 << 20 | rs1 << 15 | funct3 << 12 |
                              ((offset >> 1) & 15) << 8 | ((offset >> 11) & 1) << 7 | 0x63)


def fp32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def product(row, column, panel):
    # Every term is dyadic and the complete sum fits FP32 exactly.
    def b(k):
        mantissa = 128 + k + (column if k < 2 else 0)
        return -mantissa if k == 1 else mantissa

    return sum((128 + 8*panel + row + 2*k) * b(k) for k in range(16)) * (1 << panel) / 8192


def result(row, column):
    return fp32(product(row, column, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("attention-arithmetic", "fma-zero", "baseline", "integrated", "cross-k", "queue", "d-base", "window", "mx", "dma", "barrier"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    program = Program()
    program.legacy()
    if args.mode == "integrated":
        program.tile()
    elif args.mode in ("cross-k", "queue"):
        program.cross_k(queued=args.mode == "queue")
    elif args.mode == "d-base":
        program.d_base()
    elif args.mode == "window":
        program.window()
    elif args.mode == "mx":
        program.mxfp4()
    elif args.mode == "dma":
        program.panel_copy()
    elif args.mode == "barrier":
        program.cta_barrier()
    elif args.mode == "fma-zero":
        program.fma_zero()
    elif args.mode == "attention-arithmetic":
        program.attention_arithmetic()
    program.finish()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("dma", "barrier"):
        from panel_dma import write_dram
        write_dram(args.out / "dram.hex")
    (args.out / "kernel.hex").write_text("".join(f"{w:08x}\n" for w in program.words))
    (args.out / "events.json").write_text(json.dumps(program.events, indent=2) + "\n")


if __name__ == "__main__":
    main()
