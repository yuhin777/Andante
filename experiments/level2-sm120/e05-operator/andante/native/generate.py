"""Expose an unmarked copy of the real consumer. Optional native controls use frozen IDs."""
import argparse
import re
from pathlib import Path

MODES = ("consumer", "trace", "one_panel", "serial", "local", "premapped",
         "tile", "row", "pass", "prelocal", "pretile", "prerow",
         "uniform", "early_cap", "late_one", "late_two", "schedule")


def change(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError(f"Expected one occurrence of {original!r}")
    return text.replace(original, replacement)


def generate(src, mode):
    text, marker, _ = src.partition('extern "C" __global__')
    if not marker:
        raise ValueError("Missing simulator entry")
    text = text[text.index("#include <flashinfer"):]
    text = change(text, '#include "../markers.cuh"', '#include <cooperative_groups.h>')
    if any(x in text for x in ("andante_idx", "submit(", "andante::sync(")):
        raise ValueError("Refusing to run a simulator control on hardware")
    blocks = {"pass": 16, "prerow": 8, "row": 8, "pretile": 1, "tile": 1}.get(mode, 0)
    if mode in ("uniform", "early_cap"):
        text, count = re.subn(r'^ +asm volatile\("setmaxnreg\..+$', '', text, flags=re.M)
        if count != 4:
            raise ValueError("Unexpected register allocation sites")
    if mode in ("late_one", "late_two"):
        # A test-only canary beyond the eight count words. The last math
        # warp delays its final release on every pass, including the drain.
        flag = ("reinterpret_cast<volatile int*>(sm.base + "
                "((Layout::TOTAL + 127) / 128) * 128)[12]")
        start = "if (t >= panels) Free::acquire(slot);"
        text = change(text, start, start +
                      f"\n    if (t + 1 == lists.tiles() && !lane) {flag} = 0;")
        text = change(text, "    Free::release(slot);", """
    if (t + 1 == lists.tiles() && threadIdx.x / 32 == 7) {
      const auto start = clock64();
      while (clock64() - start < 8192) {}
      if (threadIdx.x == 224) """ + flag + """ = 1;
      __syncwarp();
    }
    Free::release(slot);""")
        text = change(text, "    Free::acquire(cursor.slot(t));",
                      "    {\n      Free::acquire(cursor.slot(t));\n"
                      f"      if (t + 1 == lists.tiles() && !lane && {flag} != 1)\n"
                      '        asm volatile("trap;");\n    }')
    if mode == "trace":
        text = change(text, "Cursor<panels>& cursor) {",
                      "Cursor<panels>& cursor, unsigned long long* log) {")
        text = change(text, "    const Lists lists = map_row(",
                      "    if (!threadIdx.x) log[row * 4] = clock64();\n    const Lists lists = map_row(")
        begin = "    for (int pass = 0; pass < 2; ++pass) {"
        text = change(text, begin, begin + "\n      if (!threadIdx.x) log[row * 4 + 1 + pass] = clock64();")
        end = "      __syncthreads();\n    }\n  }\n}"
        text = change(text, end, "      __syncthreads();\n    }\n"
                      "    if (!threadIdx.x) log[row * 4 + 3] = clock64();\n  }\n}")
    if mode == "serial":
        # Keep both physical slots and alternate phase. Wait for the previous
        # release even when the other slot would be free to accept a fill.
        text = change(text, "if (t >= panels) Free::acquire(slot);",
                      "if (t > 0) Free::acquire(cursor.slot(t - 1));")
        text = change(text, "max(0, lists.tiles() - panels)", "max(0, lists.tiles() - 1)")
    if mode.startswith("pre") or mode == "pass":
        text = change(text, "const Lists lists = map_row(tile, row, counts);",
                      "constexpr Lists lists{128, 512};")
    if blocks >= 8:
        row = "blockIdx.x % 8" if blocks == 8 else "(blockIdx.x / 2) % 8"
        text = change(text, "for (int row = 0; row < tile.scan.valid_rows; ++row) {",
                      f"for (int row = {row}; row < {row} + 1; ++row) " + "{")
    if blocks == 16:
        text = change(text, "for (int pass = 0; pass < 2; ++pass) {",
                      "for (int pass = blockIdx.x % 2; pass < blockIdx.x % 2 + 1; ++pass) {")
    return (f"#define ANDANTE_PANELS {1 if mode in ('one_panel', 'late_one') else 2}\n"
            f"#define EARLY_CAP {int(mode == 'early_cap')}\n"
            f"#define WITH_SCHEDULE {int(mode == 'schedule')}\n"
            f"#define CTA_PER_TILE {blocks}\n#define LOCAL_ONLY {int(mode in ('local', 'prelocal'))}\n"
            f"#define RECORD {int(mode == 'trace')}\n" + text + '\n#include "entry.cuh"\n')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("modes", nargs="+", choices=MODES)
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for mode in args.modes:
        (args.directory / f"{mode}.cu").write_text(generate(args.source.read_text(), mode))
