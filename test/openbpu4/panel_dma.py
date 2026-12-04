"""Global BF16 panel layout shared by the memory image and bus transfer checks."""
import struct

DRAM_BASE = 0x10000000
SOURCES = (DRAM_BASE + 0x1000, DRAM_BASE + 0x4000, DRAM_BASE + 0x9000)
LOCAL = (0, 4096)


def panel_bytes(panel):
    a = [0x3f80 + 8*panel + row + 2*k for row in range(32) for k in range(16)]
    b = [(0x4000 + 128*panel + k + (column if k < 2 else 0)) | (0x8000 if k == 1 else 0)
         for column in range(64) for k in range(16)]
    return struct.pack("<1536H", *a, *b)


def write_dram(path):
    lines = []
    for panel, address in enumerate(SOURCES):
        lines.append(f"@{(address - DRAM_BASE) // 8:x}")
        lines.extend(f"{word:016x}" for (word,) in struct.iter_unpack("<Q", panel_bytes(panel)))
    path.write_text("\n".join(lines) + "\n")
