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
MRET = 0x30200073
FENCE = 0x0330000F

CSR_SIMTMASK = 0x00A
CSR_MTVEC = 0x305
CSR_MEPC = 0x341
CSR_MCAUSE = 0x342


def r(opcode, rd, rs1, rs2, funct3=0, funct7=0):
    return funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode


def imm(rd, rs1, value, funct3=0):
    return (value & 0xfff) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | 0x13


def store_ins(funct3, rs1, rs2, offset=0):
    imm_val = offset & 0xfff
    return ((imm_val >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm_val & 0x1f) << 7) | 0x23


def load_ins(funct3, rd, rs1, offset=0):
    return ((offset & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x03


def jal_ins(offset_bytes, rd=0):
    assert -0x100000 <= offset_bytes < 0x100000 and offset_bytes % 2 == 0
    return (((offset_bytes >> 20) & 1) << 31 |
            ((offset_bytes >> 1) & 0x3ff) << 21 |
            ((offset_bytes >> 11) & 1) << 20 |
            ((offset_bytes >> 12) & 0xff) << 12 |
            (rd << 7) | 0x6f)


def csrrw(rd, csr, rs1):
    return ((csr & 0xfff) << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x73


def csrrs(rd, csr, rs1):
    return ((csr & 0xfff) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x73


def fmv_w_x(fd, rs1):
    return r(0x53, fd, rs1, 0, funct3=0, funct7=0x78)


def fmv_x_w(rd, fs1):
    return r(0x53, rd, fs1, 0, funct3=0, funct7=0x70)


def fcvt_s_w(fd, rs1):
    return r(0x53, fd, rs1, 0, funct3=0, funct7=0x68)


def st_scratch(address, data, status):
    return r(0x5b, status, address, data, 0)


def mma(a_base, b_base, status):
    return r(0x5b, status, a_base, b_base, 1)


def wait_mma(status):
    return r(0x5b, status, 0, 0, 2)


def read_tmem(column, rd):
    return r(0x5b, rd, column, 0, 3)


def dxa_desc(status, global_base, cfg):
    return r(0x5b, status, global_base, cfg, 4, 0)


def dxa_issue(status, cfg, elem_coord):
    return r(0x5b, status, cfg, elem_coord, 5, 0)


def dxa_desc_cfg(slot, elem_log2, tile_lines, total_bursts):
    return ((slot & 7) | ((elem_log2 & 3) << 3) |
            ((tile_lines & 0x3ff) << 5) | ((total_bursts & 0x1ffff) << 15))


def dxa_issue_cfg(local_dst, desc_slot, has_bar=False, bar_slot=0):
    return ((local_dst & 0xffff) | ((desc_slot & 7) << 16) |
            ((bar_slot & 7) << 19) | ((1 << 22) if has_bar else 0))


def ld16(status, base):
    return r(0x5b, status, base, 0, 6, 0)


def st16(status, base):
    return r(0x5b, status, base, 0, 7, 0)


def copy_panel(status, global_addr, local_addr):
    return r(0x5b, status, global_addr, local_addr, 0, 1)


def wait_copy(status):
    return r(0x5b, status, 0, 0, 1, 1)


def phase_expect(status, slot, count):
    return r(0x5b, status, slot, count, 2, 1)


def phase_arrive(phase, slot, participants):
    return r(0x5b, phase, slot, participants, 3, 1)


def phase_bind(status, slot):
    return r(0x5b, status, slot, 0, 4, 1)


def phase_test(ready, slot, old_phase):
    return r(0x5b, ready, slot, old_phase, 5, 1)


def phase_wait(status, slot, old_phase):
    return r(0x5b, status, slot, old_phase, 6, 1)


def shfl_op(op, rd, rs1, rs2):
    return r(0x5b, rd, rs1, rs2, op, 2)


def shfl_ctrl(bval, cval, mask):
    return (bval & 0x3f) | ((cval & 0x3f) << 6) | ((mask & 0x3f) << 12)


def window_word(lane, slot):
    if slot == 0:
        base = 0x80000000
    elif slot == 1:
        base = 0x7f800001
    elif slot == 2:
        base = 0x7fc00001
    else:
        base = 0x9a020000 + slot * 0x10100
    return (base ^ ((lane << 11) | lane)) & 0xffffffff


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

    @staticmethod
    def _li_va_words(rd, addr):
        upper = (addr + 0x800) >> 12
        low = addr - (upper << 12)
        return [
            (upper & 0xfffff) << 12 | rd << 7 | 0x37,
            imm(rd, rd, low),
            imm(rd, rd, 32, 1),  # slli rd, rd, 32
            imm(rd, rd, 32, 5),  # srli rd, rd, 32
        ]

    def emit_li_va(self, rd, addr):
        for w in self._li_va_words(rd, addr):
            self.emit(w)

    def trap_mat4x4(self):
        # Verify removed MAT4X4 (0x101081ab) raises an illegal-instruction trap
        # (mcause == 2, mepc == trap_pc), advance mepc += 4, and mret cleanly.
        self.emit(imm(16, 0, 0))
        handler_li_idx = len(self.words)
        self.words.extend([0] * 4)
        self.emit(csrrw(0, CSR_MTVEC, 10))
        trap_li_idx = len(self.words)
        self.words.extend([0] * 4)

        trap_idx = len(self.words)
        self.emit(0x101081ab, "mat4x4")
        # Return point after mret: confirm trap handler ran once.
        self.emit(imm(16, 16, 1, 4))          # xori x16, x16, 1
        self.emit(r(0x33, 28, 28, 16, 6))     # or x28, x28, x16
        skip_idx = len(self.words)
        self.emit(0)

        handler_idx = len(self.words)
        self.emit(csrrs(11, CSR_MCAUSE, 0), "trap_mcause")
        self.emit(imm(11, 11, 2, 4))          # xori x11, x11, 2
        self.emit(r(0x33, 28, 28, 11, 6))     # or x28, x28, x11
        self.emit(csrrs(12, CSR_MEPC, 0), "trap_mepc")
        self.emit(r(0x33, 13, 12, 15, 4))     # xor x13, x12, x15
        self.emit(r(0x33, 28, 28, 13, 6))     # or x28, x28, x13
        self.emit(imm(12, 12, 4))             # addi x12, x12, 4
        self.emit(csrrw(0, CSR_MEPC, 12))     # csrw mepc, x12
        self.emit(imm(16, 0, 1))              # li x16, 1
        self.emit(MRET, "trap_mret")

        after_idx = len(self.words)
        self.words[skip_idx] = jal_ins((after_idx - skip_idx) * 4)
        self.words[handler_li_idx:handler_li_idx + 4] = self._li_va_words(10, BASE + handler_idx * 4)
        self.words[trap_li_idx:trap_li_idx + 4] = self._li_va_words(15, BASE + trap_idx * 4)
        self.emit(imm(17, 28, 0), "trap_done")

    def finish(self):
        # Convert any nonzero error value in x28 to 1 so FAIL always lands at BASE + 0x5000.
        self.emit(r(0x33, 28, 0, 28, 3))           # sltu x28,x0,x28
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

    def lsu_coalesce(self):
        # Exercise 64-bit LSU store and load coalescing for sh/lh/lhu (4 lanes/dword)
        # and sw/lw (2 lanes/dword) inside an active CTA.
        self.emit(r(0x33, 1, 0, 0, funct7=0x60))   # lane tid
        self.li(10, 0x10020000)
        self.emit(imm(11, 1, 1, 1))                # tid << 1
        self.emit(r(0x33, 10, 10, 11))             # addr = 0x10020000 + 2*tid
        self.emit(imm(11, 1, 1, 7))                # tid & 1
        self.emit(imm(11, 11, 15, 1))              # (tid & 1) << 15
        self.emit(imm(12, 1, 3, 1))                # tid * 8
        self.emit(r(0x33, 12, 12, 1, funct7=0x20)) # tid * 7
        self.emit(r(0x33, 11, 11, 12, 6))
        self.li(12, 0x1200)
        self.emit(r(0x33, 11, 11, 12, 6))
        self.emit(store_ins(1, 10, 11))            # sh
        self.emit(FENCE)
        self.emit(load_ins(5, 14, 10), "coalesce_lhu")
        self.emit(load_ins(1, 15, 10), "coalesce_lh")

        self.li(10, 0x10020100)
        self.emit(imm(11, 1, 2, 1))                # tid << 2
        self.emit(r(0x33, 10, 10, 11))             # addr = 0x10020100 + 4*tid
        self.emit(imm(11, 1, 1, 7))                # tid & 1
        self.emit(imm(11, 11, 31, 1))              # (tid & 1) << 31
        self.li(12, 0x13570000)
        self.emit(r(0x33, 11, 11, 12, 6))
        self.emit(imm(12, 1, 4, 1))                # tid * 16
        self.emit(r(0x33, 12, 12, 1))              # tid * 17
        self.emit(r(0x33, 11, 11, 12, 6))
        self.emit(store_ins(2, 10, 11))            # sw
        self.emit(FENCE)
        self.emit(load_ins(2, 14, 10), "coalesce_lw")
        self.emit(imm(15, 14, 32, 5), "coalesce_lw_hi")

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
        self.lsu_coalesce()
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
        # Raw 32-bit patterns in f0..f15 include -0.0, sNaN payloads, and qNaN payloads.
        self.emit(imm(2, 1, 11, 1))
        self.emit(r(0x33, 2, 2, 1, 6))             # x2 = (lane << 11) | lane
        self.li(10, 495)
        self.li(14, 496)
        self.li(15, 497)
        for slot in range(16):
            if slot == 0:
                base = 0x80000000
            elif slot == 1:
                base = 0x7f800001
            elif slot == 2:
                base = 0x7fc00001
            else:
                base = 0x9a020000 + slot * 0x10100
            self.li(4, base)
            self.emit(r(0x33, 5, 4, 2, 4))
            self.emit(fmv_w_x(slot, 5))

        # Rejections before legal ST16(495): out-of-range, divergent base, partial mask.
        self.emit(st16(20, 15), "invalid_range_store")
        self.emit(st16(20, 1), "invalid_divergent_store")
        self.li(17, 0xfffffffe)
        self.emit(csrrw(0, CSR_SIMTMASK, 17))
        self.emit(st16(20, 10), "invalid_partial_store")
        self.li(17, -1)
        self.emit(csrrw(0, CSR_SIMTMASK, 17))

        # Store f0..f15 to unaligned column 495..510.
        self.emit(st16(20, 10), "store_window")
        # Clobber f0..f15 with sentinels before testing rejected and legal LD16.
        for slot in range(16):
            self.li(5, 0x11111111 + slot)
            self.emit(fmv_w_x(slot, 5))

        self.emit(ld16(20, 15), "invalid_range_load")
        for slot in range(16):
            self.emit(fmv_x_w(12, slot), f"invalid_cleared_f{slot}")

        self.emit(ld16(20, 10), "load_window")
        for slot in range(16):
            self.emit(fmv_x_w(12, slot), f"f{slot}")
            self.emit(imm(13, 12, 0), f"f_copy{slot}")

        # Compare the same words and dependency copies using legacy scalar READ.
        for slot in range(16):
            self.li(11, 495 + slot)
            self.emit(read_tmem(11, 12), f"scalar{slot}")
            self.emit(imm(13, 12, 0), f"scalar_copy{slot}")

        # Mixed written/unwritten load at 496: column 511 (f15) must be 0xffffffff.
        self.emit(ld16(20, 14), "load_shifted")
        for slot in range(16):
            self.emit(fmv_x_w(12, slot), f"shifted{slot}")

        self.emit(ld16(20, 1), "invalid_divergent_load")
        self.emit(fmv_x_w(12, 0), "invalid_divergent_f0")
        self.emit(fmv_x_w(12, 15), "invalid_divergent_f15")

        # Partial-mask rejected LD16 writes 0xffffffff only on active lanes.
        self.emit(ld16(20, 10), "load_before_partial")
        self.li(17, 0xaaaa5555)
        self.emit(csrrw(0, CSR_SIMTMASK, 17))
        self.emit(ld16(20, 10), "invalid_partial_load")
        self.li(17, -1)
        self.emit(csrrw(0, CSR_SIMTMASK, 17))
        self.emit(fmv_x_w(12, 0), "partial_f0")
        self.emit(fmv_x_w(12, 15), "partial_f15")

        self.emit(ld16(20, 10), "load_before_release")
        self.emit(END_WARP, "end")

        self.emit(START_WARP, "start2")
        self.li(10, 495)
        self.emit(ld16(20, 10), "fresh_load")
        for slot in range(16):
            self.emit(fmv_x_w(12, slot), f"fresh_f{slot}")
        self.emit(read_tmem(10, 12), "fresh_read")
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

    def stage_mx_scales(self, scale_window, scale_a, scale_b):
        self.emit(imm(6, 1, 3, 7))
        self.emit(imm(7, 1, 2, 5))
        self.emit(imm(7, 7, 3, 7))
        for slot in range(16):
            column = scale_window + slot
            kind = {scale_a: 0, scale_b: 1, scale_b+1: 2}.get(column)
            if kind is None:
                self.li(9, 0x8383)
            else:
                self.emit(imm(4, 6, 124 + kind))
                self.emit(imm(5, 7, 129 - kind))
                self.emit(imm(5, 5, 8, 1))
                self.emit(r(0x33, 9, 5, 4, 6))
            self.emit(fmv_w_x(slot, 9))
        self.li(11, scale_window)
        self.emit(st16(20, 11), "write_scales")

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
        self.stage_mx_scales(SCALE_WINDOW, SCALE_A, SCALE_B)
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
                    self.emit(fmv_w_x(reg, 11))
                name = f"attention_{op}_{i}"
                self.emit(r(0x53, 3, 1, 2, funct3, funct7))
                self.emit(fmv_x_w(12, 3), name)
                self.emit(imm(13, 12, 0), name + "_copy")
        self.emit(END_WARP, "end")

    def fma_zero(self):
        self.start_tile()
        # Keep a known normal product in the multiply pipeline before each test.
        for freg, bits in [(1, 0x40000000), (2, 0x40400000), (3, 0x3f000000),
                           (4, 0), (5, 0x80000000), (9, 0x7f800000)]:
            self.li(11, bits)
            self.emit(fmv_w_x(freg, 11))
        self.emit(imm(11, 1, 1, 7))
        self.emit(imm(11, 11, 30, 1))
        self.emit(fmv_w_x(8, 11))                   # odd lanes hold 2.0
        cases = [(4, 2, "fma_zero_a"), (1, 5, "fma_zero_b"), (8, 2, "fma_mixed"),
                 (4, 9, "fma_zero_infinity")]
        for a, b, name in cases:
            self.emit(r(0x53, 6, 1, 2, 0, 0x08))    # fmul.s 2.0 * 3.0
            self.emit((3 << 27) | r(0x43, 7, a, b)) # fmadd.s a,b,0.5
            self.emit(fmv_x_w(12, 7), name)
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
        self.emit(copy_panel(20, 22, 0), "copy_first")
        self.emit(wait_copy(20), "copied_first")
        self.emit(copy_panel(20, 23, 25), "copy_second")
        self.emit(mma(0, 26, 21), "panel_first")
        self.emit(wait_copy(20), "copied_second")
        self.emit(copy_panel(20, 24, 0), "copy_third")
        self.emit(mma(25, 27, 21), "panel_second")
        self.emit(wait_copy(20), "copied_third")
        self.emit(mma(0, 19, 21), "panel_third")
        self.emit(wait_mma(20), "panel_wait")
        self.read_tile("dma_sum")

        self.li(11, SOURCES[0] + 8)
        self.emit(copy_panel(20, 11, 0), "invalid_global_align")
        self.li(11, 4)
        self.emit(copy_panel(20, 22, 11), "invalid_local_align")
        self.li(11, 64000)
        self.emit(copy_panel(20, 22, 11), "invalid_local_bounds")
        self.emit(copy_panel(20, 22, 25), "copy_probe_first")
        self.emit(copy_panel(20, 23, 0), "copy_probe_second")
        self.emit(END_WARP, "end")
        self.emit(START_WARP, "start2")
        self.emit(wait_copy(20), "fresh_copy_wait")
        self.emit(read_tmem(0, 12), "fresh_read")
        self.emit(END_WARP, "end2")

    def dxa(self):
        from panel_dma import LOCAL, SOURCES

        self.start_tile()
        for reg, address in zip((22, 23, 24), SOURCES):
            self.li(reg, address)

        # Rejections: unprogrammed slot 7, bad DXA_DESC fields, bad coords, unbound inline bar.
        self.li(10, dxa_issue_cfg(0, 7))
        self.emit(dxa_issue(20, 10, 0), "invalid_dxa_unprog")
        self.li(11, SOURCES[0] + 32)
        self.li(12, dxa_desc_cfg(7, 2, 8, 16))
        self.emit(dxa_desc(20, 11, 12), "invalid_dxa_desc_align")
        self.li(12, dxa_desc_cfg(7, 2, 0, 16))
        self.emit(dxa_desc(20, 22, 12), "invalid_dxa_desc_zero")
        self.li(12, dxa_desc_cfg(7, 2, 8, 15))
        self.emit(dxa_desc(20, 22, 12), "invalid_dxa_desc_bursts")

        # Program descriptors across all four element sizes (4B, 2B, 1B, 8B):
        # slot 0 = 8-line A-only (panel 2), slot 1 = 16-line B-only (panel 0),
        # slot 2 = 24-line full panel (panel 1), slot 3 = 16-line B-only (panel 2).
        self.li(12, dxa_desc_cfg(0, 2, 8, 48))
        self.emit(dxa_desc(20, 24, 12), "dxa_desc0")
        self.li(12, dxa_desc_cfg(1, 1, 16, 48))
        self.emit(dxa_desc(20, 22, 12), "dxa_desc1")
        self.li(12, dxa_desc_cfg(2, 0, 24, 48))
        self.emit(dxa_desc(20, 23, 12), "dxa_desc2")
        self.li(12, dxa_desc_cfg(3, 3, 16, 48))
        self.emit(dxa_desc(20, 24, 12), "dxa_desc3")

        self.li(10, dxa_issue_cfg(0, 0))
        self.li(11, 1)
        self.emit(dxa_issue(20, 10, 11), "invalid_dxa_coord_align")
        self.li(11, 528)  # 528 * 4 + 1024 = 3136 > 3072
        self.emit(dxa_issue(20, 10, 11), "invalid_dxa_coord_oob")
        self.li(10, dxa_issue_cfg(0, 0, has_bar=True, bar_slot=5))
        self.emit(dxa_issue(20, 10, 0), "invalid_dxa_inline_bar")

        # Transfer 1: 16-line B-only of panel 0 to scratch 1024..3071 (slot 1, elem_coord=512),
        # overlapped with 8 disjoint OP_STORE writes for panel 0 A lines 0..7.
        self.li(10, 0)
        self.li(11, 1)
        self.emit(phase_expect(20, 10, 11), "dxa1_expect")
        self.emit(phase_arrive(25, 10, 11), "dxa1_arrive")
        self.li(10, dxa_issue_cfg(1024, 1, has_bar=True, bar_slot=0))
        self.li(11, 512)
        self.emit(dxa_issue(20, 10, 11), "dxa1_issue")
        # Write panel 0 A (lines 0..7) via disjoint OP_STORE while slot 1 copies B (lines 8..23).
        self.li(4, 0x3f80)
        self.emit(imm(5, 3, 1, 1))
        self.emit(r(0x33, 5, 5, 4))
        self.emit(imm(16, 2, 0))
        self.li(10, 0)
        for line in range(8):
            self.emit(r(0x33, 15, 16, 5))
            self.emit(imm(6, 15, 2))
            self.emit(imm(6, 6, 16, 1))
            self.emit(r(0x33, 7, 6, 15, 6))
            self.emit(st_scratch(10, 7, 20), f"dxa1_store{line}")
            if line + 1 < 8:
                self.emit(imm(10, 10, 128))
                self.emit(imm(16, 16, 4))
        self.li(10, 0)
        self.emit(phase_wait(20, 10, 25), "dxa1_wait")

        # Transfer 2: 24-line full panel 1 to LOCAL[1] (4096), overlapped with MMA0 on panel 0.
        self.li(10, 1)
        self.li(11, 1)
        self.emit(phase_expect(20, 10, 11), "dxa2_expect")
        self.emit(phase_arrive(25, 10, 11), "dxa2_arrive")
        self.li(10, dxa_issue_cfg(LOCAL[1], 2, has_bar=True, bar_slot=1))
        self.emit(dxa_issue(20, 10, 0), "dxa2_issue")
        self.li(26, 1024)
        self.emit(mma(0, 26, 21), "dxa_mma0")
        self.li(10, 1)
        self.emit(phase_wait(20, 10, 25), "dxa2_wait")

        # Transfer 3: 8-line A-only of panel 2 to 0..1023, overlapped with MMA1 on panel 1.
        self.li(10, 2)
        self.li(11, 1)
        self.emit(phase_expect(20, 10, 11), "dxa3_expect")
        self.emit(phase_arrive(25, 10, 11), "dxa3_arrive")
        self.li(10, dxa_issue_cfg(0, 0, has_bar=True, bar_slot=2))
        self.emit(dxa_issue(20, 10, 0), "dxa3_issue")
        self.li(27, LOCAL[1])
        self.li(19, (1 << 31) | (LOCAL[1] + 1024))
        self.emit(mma(27, 19, 21), "dxa_mma1")
        self.li(10, 2)
        self.emit(phase_wait(20, 10, 25), "dxa3_wait")

        # Transfer 4: 16-line B-only of panel 2 to 1024..3071 (slot 3, elem_coord=128), then MMA2.
        self.li(10, 3)
        self.li(11, 1)
        self.emit(phase_expect(20, 10, 11), "dxa4_expect")
        self.emit(phase_arrive(25, 10, 11), "dxa4_arrive")
        self.li(10, dxa_issue_cfg(1024, 3, has_bar=True, bar_slot=3))
        self.li(11, 128)
        self.emit(dxa_issue(20, 10, 11), "dxa4_issue")
        self.li(10, 3)
        self.emit(phase_wait(20, 10, 25), "dxa4_wait")
        self.li(19, (1 << 31) | 1024)
        self.emit(mma(0, 19, 21), "dxa_mma2")
        self.emit(wait_mma(20), "dxa_final_wait")
        self.read_tile("dxa_sum")

        # Back-to-back DXA_ISSUE_1D probes CPHOLD on req_op == 5 and END drain.
        self.li(10, dxa_issue_cfg(8192, 0))
        self.emit(dxa_issue(20, 10, 0), "dxa_probe1")
        self.li(10, dxa_issue_cfg(9216, 0))
        self.emit(dxa_issue(20, 10, 0), "dxa_probe2")
        self.emit(END_WARP, "end")

        self.emit(START_WARP, "start2")
        self.emit(wait_copy(20), "fresh_copy_wait")
        self.emit(read_tmem(0, 12), "fresh_read")
        self.emit(END_WARP, "end2")

    def tmem_a(self):
        from mxfp4 import D_BASE, SCALE_A, SCALE_B, SCALE_WINDOW, line_seed

        self.start_tile()
        # 1) Stage BF16 panel 0 A into TMEM 504..511 via ST16(496); fill SMEM A with panel 1.
        for w in range(8):
            self.li(5, 0xdeadbeef)
            self.emit(fmv_w_x(w, 5))
            base_word = ((0x3f82 + 4 * w) << 16) | (0x3f80 + 4 * w)
            self.li(4, base_word)
            self.emit(imm(5, 1, 16, 1))
            self.emit(r(0x33, 5, 5, 1, 6))       # (tid << 16) | tid
            self.emit(r(0x33, 6, 4, 5))          # base_word + (tid << 16 | tid)
            self.emit(fmv_w_x(8 + w, 6))
        self.li(10, 496)
        self.emit(st16(20, 10), "stage_bf16_a")
        self.operand(0, 8, is_b=False, panel=1)  # distinct SMEM A to detect accidental SMEM read
        self.operand(1024, 16, is_b=True, panel=0)
        self.operand(4096, 16, is_b=True, panel=1)

        self.li(22, 504)
        self.li(23, 1024 | (1 << 29))
        self.emit(mma(22, 23, 20), "bf16_tmem_a")
        self.emit(wait_mma(20), "bf16_tmem_a_wait")
        self.read_tile("bf16_tmem_a", 0)

        self.li(23, 4096 | (1 << 29) | (1 << 31))
        self.emit(mma(22, 23, 20), "bf16_tmem_a_acc")
        self.emit(wait_mma(20), "bf16_tmem_a_acc_wait")
        self.read_tile("bf16_tmem_a_acc", 0)

        # Invalid A_TMEM rejections: misaligned, >504, unwritten, D overlap, BF16 rs1[31:25]!=0.
        for label, a_desc in (
            ("align", 506 | (64 << 16)),
            ("range", 508 | (64 << 16)),
            ("unwritten", 128 | (64 << 16)),
            ("overlap_d", 60 | (64 << 16)),
            ("overlap_hi", 504 | (448 << 16)),
            ("reserved", 504 | (64 << 16) | (1 << 25)),
        ):
            self.li(10, a_desc)
            self.li(11, 1024 | (1 << 29))
            self.emit(mma(10, 11, 20), f"invalid_tma_{label}")

        # 2) MXFP4 A_TMEM staged at TMEM 16..23, scales at 320..335, B at SMEM 1024.
        self.emit(imm(14, 1, 2, 5))              # row_group = tid // 4
        self.emit(imm(15, 1, 3, 7))              # row_mod4 = tid & 3
        self.emit(imm(15, 15, 3, 1))             # 8 * (tid & 3)
        self.li(17, 0)
        for g in range(8):
            self.emit(imm(16, 14, g, 4))         # xor x16, row_group, g
            self.emit(imm(16, 16, 1, 3))         # sltiu x16, x16, 1
            self.emit(r(0x33, 16, 0, 16, funct7=0x20))
            self.li(18, line_seed(0, False, g))
            self.emit(r(0x33, 16, 16, 18, 7))
            self.emit(r(0x33, 17, 17, 16, 6))
        for w in range(8):
            self.emit(imm(16, 15, w))            # idx = 8 * (tid & 3) + w
            self.emit(imm(18, 16, 5, 1))
            self.emit(r(0x33, 18, 16, 18, 6))
            self.emit(imm(19, 16, 13, 1))
            self.emit(r(0x33, 18, 18, 19, 6))
            self.emit(imm(19, 16, 24, 1))
            self.emit(r(0x33, 18, 18, 19, 6))
            self.emit(r(0x33, 18, 17, 18, 4))
            self.emit(fmv_w_x(w, 18))
        self.li(10, 16)
        self.emit(st16(20, 10), "stage_mx_a")
        self.stage_mx_scales(SCALE_WINDOW, SCALE_A, SCALE_B)
        # Recompute x8 for mx_panel(0, True) and poison SMEM 0..1023.
        self.emit(imm(8, 1, 5, 1))
        self.emit(r(0x33, 8, 8, 1, 6))
        for shift in (13, 24):
            self.emit(imm(9, 1, shift, 1))
            self.emit(r(0x33, 8, 8, 9, 6))
        self.mx_panel(0, True)
        self.li(10, 0)
        self.li(5, 0xdeadbeef)
        for line in range(8):
            self.emit(st_scratch(10, 5, 20), "store")
            if line + 1 < 8:
                self.emit(imm(10, 10, 128))
        a = 16 | (D_BASE << 16) | ((SCALE_A & 127) << 25)
        b = 1024 | (SCALE_B << 16) | ((SCALE_A >> 7) << 25) | (1 << 29) | (1 << 30)
        self.li(22, a)
        self.li(23, b)
        self.emit(mma(22, 23, 20), "mx_tmem_a")
        self.emit(wait_mma(20), "mx_tmem_a_wait")
        self.read_tile("mx_tmem_a", D_BASE)

        # 3) Queued D -> TMEM-A handoff: X writes D[256..319] with BF16 pairs,
        #    Y immediately reads TMEM-A[312..319] into D[320..383].
        self.emit(imm(14, 3, 1, 3))              # sltiu x14, x3, 1 (k == 0)
        self.emit(r(0x33, 14, 0, 14, funct7=0x20))
        self.li(10, 0)
        for line in range(8):
            self.emit(imm(15, 2, 4 * line))      # r = 4*line + tid//8
            self.li(16, 0x37803f80)
            self.emit(r(0x33, 15, 16, 15))
            self.emit(r(0x33, 15, 15, 14, 7))
            self.emit(st_scratch(10, 15, 20), "store")
            if line + 1 < 8:
                self.emit(imm(10, 10, 128))

        # B_X at 1024: k==0 -> {bf16(127 + c%4), 0x3f80}, else 0.
        self.emit(imm(15, 2, 3, 7))              # c % 4
        self.emit(imm(15, 15, 127))              # 127 + (c % 4)
        self.emit(fcvt_s_w(3, 15))
        self.emit(fmv_x_w(15, 3))
        self.li(16, 0xffff0000)
        self.emit(r(0x33, 15, 15, 16, 7))
        self.li(16, 0x3f80)
        self.emit(r(0x33, 15, 15, 16, 6))
        self.emit(r(0x33, 15, 15, 14, 7))
        self.li(10, 1024)
        for line in range(16):
            self.emit(st_scratch(10, 15, 20), "store")
            if line + 1 < 16:
                self.emit(imm(10, 10, 128))

        # B_Y at 4096: b0 = k==0 ? bf16(1+c) : bf16(1+((c+k)%4)), b1 = bf16(1+((c+k+1)%4)).
        self.emit(r(0x33, 15, 2, 3))             # c_base + k (mod 4 matches c + k)
        self.emit(imm(16, 15, 3, 7))             # (c + k) % 4
        self.emit(imm(16, 16, 1))                # 1 + ((c + k) % 4)
        self.emit(fcvt_s_w(3, 16))
        self.emit(fmv_x_w(16, 3))
        self.emit(imm(16, 16, 16, 5))            # b0_nonk0 = bf16(1 + ((c+k)%4))

        self.emit(imm(17, 15, 1))
        self.emit(imm(17, 17, 3, 7))             # (c + k + 1) % 4
        self.emit(imm(17, 17, 1))                # 1 + ((c + k + 1) % 4)
        self.emit(fcvt_s_w(1, 17))
        self.emit(fmv_x_w(17, 1))
        self.li(18, 0xffff0000)
        self.emit(r(0x33, 17, 17, 18, 7))        # b1_hi = bf16(...) << 16

        self.li(10, 4096)
        for line in range(16):
            self.emit(imm(18, 2, 4 * line + 1))  # 1 + c
            self.emit(fcvt_s_w(2, 18))
            self.emit(fmv_x_w(18, 2))
            self.emit(imm(18, 18, 16, 5))        # bf16(1 + c)
            self.emit(r(0x33, 18, 18, 14, 7))    # k==0 ? bf16(1+c) : 0
            self.emit(r(0x33, 19, 0, 14, funct7=0x20))
            self.emit(imm(19, 19, -1))           # ~mask_k0
            self.emit(r(0x33, 19, 16, 19, 7))    # k!=0 ? b0_nonk0 : 0
            self.emit(r(0x33, 18, 18, 19, 6))
            self.emit(r(0x33, 18, 18, 17, 6))    # (b1 << 16) | b0
            self.emit(st_scratch(10, 18, 20), "store")
            if line + 1 < 16:
                self.emit(imm(10, 10, 128))

        self.li(22, 256 << 16)
        self.li(23, 1024)
        self.li(24, (320 << 16) | 312)
        self.li(25, 4096 | (1 << 29))
        self.emit(mma(22, 23, 20), "queued_x")
        self.emit(mma(24, 25, 21), "queued_y")
        self.emit(wait_mma(20), "queued_wait")
        self.read_tile("queued_tmem_a", 320)
        self.emit(END_WARP, "end")

    def shuffle(self):
        self.start_tile()
        # x3 = 0x100 + 13 * tid
        self.emit(imm(3, 1, 3, 1))
        self.emit(imm(4, 1, 2, 1))
        self.emit(r(0x33, 3, 3, 4))
        self.emit(r(0x33, 3, 3, 1))
        self.emit(imm(3, 3, 0x100))

        cases = [
            ("shfl_up_full", 0, 3, 31, 0),
            ("shfl_down_full", 1, 5, 31, 0),
            ("shfl_bfly_full", 2, 16, 31, 0),
            ("shfl_idx_full", 3, 19, 31, 0),
            ("shfl_up_seg8", 0, 2, 7, 0x18),
            ("shfl_down_seg8", 1, 3, 7, 0x18),
            ("shfl_bfly_seg8", 2, 4, 7, 0x18),
            ("shfl_idx_seg8", 3, 5, 7, 0x18),
            ("shfl_down_clamp", 1, 3, 10, 0x10),
            ("shfl_bfly_clamp", 2, 4, 10, 0x10),
            ("shfl_idx_clamp", 3, 12, 10, 0x10),
        ]
        for name, op, bval, cval, mask in cases:
            self.li(10, shfl_ctrl(bval, cval, mask))
            self.emit(shfl_op(op, 12, 3, 10), name)
            self.emit(imm(13, 12, 0), f"{name}_copy")

        # Lane-varying bval = 31 - tid reverses the warp via SHFL.IDX.
        self.li(10, shfl_ctrl(31, 31, 0))
        self.emit(r(0x33, 10, 10, 1, funct7=0x20))
        self.emit(shfl_op(3, 12, 3, 10), "shfl_idx_var")
        self.emit(imm(13, 12, 0), "shfl_idx_var_copy")

        # Inactive-lane masking via SIMTMASK CSR (0x00a).
        self.li(22, 0xdead0000)
        self.emit(r(0x33, 22, 22, 1, 6))
        self.emit(imm(12, 22, 0))
        self.emit(imm(14, 22, 0))
        self.li(23, 0x00ff00ff)
        self.emit(csrrw(0, CSR_SIMTMASK, 23))
        self.li(10, shfl_ctrl(8, 31, 0))
        self.emit(shfl_op(2, 12, 3, 10), "shfl_masked_bfly")
        self.li(10, shfl_ctrl(2, 31, 0))
        self.emit(shfl_op(3, 14, 3, 10), "shfl_masked_idx")
        self.li(23, -1)
        self.emit(csrrw(0, CSR_SIMTMASK, 23))
        self.emit(imm(13, 12, 0), "shfl_masked_bfly_arch")
        self.emit(imm(13, 14, 0), "shfl_masked_idx_arch")
        self.emit(END_WARP, "end")

    def cta_barrier(self):
        from panel_dma import SOURCES

        self.li(4, 4)
        self.emit(START_WARP | (4 << 15), "start_four")
        self.emit(r(0x33, 1, 0, 0, funct7=0x60), "lane_tid")
        self.emit((0x00e << 20) | (2 << 12) | (2 << 7) | 0x73, "thread_base")
        self.emit(r(0x33, 1, 1, 2), "cta_tid")
        self.emit(imm(2, 1, 5, 5))               # warp index in CTA
        self.emit(imm(3, 1, 1000))
        self.emit(fmv_w_x(0, 3))                 # private f0 = 1000 + cta_tid
        self.emit(imm(3, 1, 2000))
        self.emit(fmv_w_x(1, 3))                 # private f1 = 2000 + cta_tid
        self.li(4, 4)
        self.li(5, 2)
        self.li(8, SOURCES[0])
        self.li(9, 1024)

        targets = {}
        branches = []

        def branch(rs1, rs2, funct3, label):
            branches.append((len(self.words), rs1, rs2, funct3, label))
            self.emit(0)

        def mark(label):
            targets[label] = len(self.words)

        branch(2, 0, 1, "all_arrive")
        self.li(10, dxa_desc_cfg(0, 2, 24, 48))
        self.emit(dxa_desc(20, 8, 10), "dxa_cfg")
        self.emit(phase_expect(20, 0, 5), "expect_pair")
        mark("all_arrive")
        self.emit(phase_arrive(6, 0, 4), "arrive_pair")
        branch(2, 0, 1, "wait_pair")
        self.emit(imm(7, 0, 0))
        for _ in range(64):
            self.emit(imm(7, 7, 1))
        self.li(10, dxa_issue_cfg(0, 0, has_bar=True, bar_slot=0))
        self.emit(dxa_issue(20, 10, 0), "bound_copy")
        self.emit(wait_copy(20), "copy_wait")
        self.emit(phase_bind(20, 0), "bind_mma")
        self.emit(mma(0, 9, 21), "bound_mma")
        mark("wait_pair")
        self.emit(phase_wait(7, 0, 6), "wait_pair")
        self.emit(fmv_x_w(12, 0), "private_before")
        self.emit(fmv_x_w(12, 1), "private_f1_before")
        self.read_tile("barrier_d")

        branch(2, 0, 1, "all_rearm")
        self.emit(ld16(20, 0), "producer_load")
        mark("all_rearm")
        self.emit(phase_arrive(6, 0, 4), "arrive_again")
        self.emit(phase_wait(7, 0, 6), "wait_again")
        self.emit(fmv_x_w(12, 0), "private_after")
        self.emit(END_WARP, "end_four")

        self.emit(START_WARP, "fresh_start")
        self.emit(phase_test(7, 0, 0), "fresh_phase")
        self.emit(ld16(20, 0), "fresh_ld16")
        self.emit(fmv_x_w(12, 0), "fresh_slot")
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
    parser.add_argument(
        "mode",
        choices=("attention-arithmetic", "fma-zero", "integrated", "cross-k",
                 "queue", "d-base", "window", "mx", "dma", "dxa", "tmem-a",
                 "shuffle", "barrier"),
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    program = Program()
    program.emit(imm(28, 0, 0))
    if args.mode == "integrated":
        program.trap_mat4x4()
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
    elif args.mode == "dxa":
        program.dxa()
    elif args.mode == "tmem-a":
        program.tmem_a()
    elif args.mode == "shuffle":
        program.shuffle()
    elif args.mode == "barrier":
        program.cta_barrier()
    elif args.mode == "fma-zero":
        program.fma_zero()
    elif args.mode == "attention-arithmetic":
        program.attention_arithmetic()
    program.finish()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("dma", "dxa", "barrier"):
        from panel_dma import write_dram
        write_dram(args.out / "dram.hex")
    (args.out / "kernel.hex").write_text("".join(f"{w:08x}\n" for w in program.words))
    (args.out / "events.json").write_text(json.dumps(program.events, indent=2) + "\n")


if __name__ == "__main__":
    main()
