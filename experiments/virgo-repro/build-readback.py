"""Build a diagnostic ELF in a fresh sibling of the original kernel directory.

Source the artifact's scripts/toolchain_env.sh first. Pass the kernel directory
created by build-small-kernels.sh (sgemm_gemmini_dma or flash_attention).
"""

import argparse
from pathlib import Path
import shutil
import struct
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("kernel", type=Path)
parser.add_argument("--flash-triage", action="store_true",
                    help="read the first 16 QK, P and PV values from the debug taps")
args = parser.parse_args()
source = args.kernel.resolve()
if args.flash_triage and source.name != "flash_attention":
    parser.error("--flash-triage requires flash_attention")
if source.name == "sgemm_gemmini_dma":
    m, n, k = struct.unpack_from("<III", (source / "args.bin").read_bytes())
    if (m, n, k) != (128, 128, 128):
        raise ValueError("The full-matrix check uses the 128³ GEMM")
    filename, first, size = "kernel.cpp", 0xc0000000, m * n * 2
elif source.name == "flash_attention":
    filename, first, size = "kernel.gemmini.cpp", 0xd6000000, 64 * 64 * 4
else:
    raise ValueError("Expected one of the two small Virgo kernel directories")
suffix = "-triage" if args.flash_triage else "-readback"
work = source.with_name(source.name + suffix)
shutil.copytree(source, work)
kernel = work / filename
code = kernel.read_text()
if code.count("MARK_END();") != 1:
    raise ValueError("Expected exactly one end marker")
# Signal FESVR only once the kernel has executed the measured region. Other
# lanes retain their original control flow. FESVR reads the named signature
# through the coherent host interface, including lines resident in L2.
signal = r'asm volatile("fence rw,rw\n\tla t0, tohost\n\tli t1, 1\n\tsw t1, 0(t0)\n1: j 1b" ::: "t0","t1","memory");'
if filename == "kernel.gemmini.cpp":
    code = code.replace("constexpr bool DEBUG = false;", "constexpr bool DEBUG = true;")
    if args.flash_triage:
        first, size = 0xd8000000, 3 * 16 * 4
        signal = """volatile float *dst = reinterpret_cast<volatile float *>(0xd8000000UL);
        for (int i = 0; i < 16; ++i) {
            dst[i] = ((volatile float*)0xd0000000UL)[i];
            dst[16 + i] = ((volatile float*)0xd2000000UL)[i];
            dst[32 + i] = ((volatile float*)0xd6000000UL)[i];
        }
        """ + signal
    signal = "if (task_id == 0) { " + signal + " }"
kernel.write_text(code.replace("MARK_END();", "MARK_END();\n    " + signal))
(work / "readback.mk").write_text(
    f"VX_LDFLAGS += -Wl,--defsym=begin_signature={first:#x},--defsym=end_signature={first + size:#x}\n"
)
subprocess.run(["make", "-B", "-f", "Makefile", "-f", "readback.mk", "kernel.radiance.elf"],
               cwd=work, check=True)
