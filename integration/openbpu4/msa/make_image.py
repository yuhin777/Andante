"""Place code and panel data into the full-core testbench memories."""
import struct
from pathlib import Path


def write_words(path, data, fmt, digits):
    with path.open("w") as output:
        for (word,) in struct.iter_unpack(fmt, data):
            output.write(f"{word:0{digits}x}\n")


code = Path("kernel.text").read_bytes()
panels = Path("panels.bin").read_bytes()
constants = Path("kernel.data").read_bytes()
if not 0x4000 < len(code) <= 0x5000:
    raise ValueError("program does not fit its instruction memory layout")
dram = bytearray(0x40000)
if len(panels) != 54 * 3072 or len(constants) > len(dram) - 0x3c000:
    raise ValueError("panel or constant data exceeds its assigned region")
dram[:len(panels)] = panels
dram[0x3c000:0x3c000 + len(constants)] = constants
write_words(Path("kernel.hex"), code.ljust(32768, b"\0"), "<I", 8)
write_words(Path("dram.hex"), dram, "<Q", 16)
