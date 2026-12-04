"""Deterministic warp store inputs and the Vortex MXFP4 numerical oracle."""
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vortex_blackwell"))
from reference import mxfp4_dot64_fp32

D_BASE = 80
SCALE_WINDOW = 320
SCALE_A = 325
SCALE_B = 331


def line_seed(panel, is_b, line):
    value = 1 + line + 32*int(is_b) + 79*panel
    # Hash each 128-byte line so signed E2M1 nibbles vary across K and panels.
    value = ((value ^ (value >> 16)) * 0x45d9f3b) & 0xffffffff
    value = ((value ^ (value >> 16)) * 0x45d9f3b) & 0xffffffff
    return value ^ (value >> 16)


def vector(panel, is_b, index):
    seed = line_seed(panel, is_b, index // 4)
    lanes = range(8*(index % 4), 8*(index % 4) + 8)
    return [seed ^ (lane | lane << 5 | lane << 13 | lane << 24) for lane in lanes]


def scale(lane, kind):
    return (124 + kind + (lane % 4)) | ((129 - kind + (lane // 4 % 4)) << 8)


@lru_cache(None)
def expected(row, column, accumulated):
    sa = scale(row, 0)
    sb = scale(column % 32, 1 + column // 32)
    first = mxfp4_dot64_fp32(vector(0, False, row), vector(0, True, column), sa, sb, 0, False)
    if not accumulated:
        return first
    return mxfp4_dot64_fp32(vector(1, False, row), vector(1, True, column), sa, sb, first, True)
