"""Build a diagnostic ELF in a fresh sibling of the original kernel directory.

Source the artifact's scripts/toolchain_env.sh first. Pass the kernel directory
created by build-small-kernels.sh (sgemm_gemmini_dma or flash_attention).
"""

from pathlib import Path
import shutil
import subprocess
import sys

source = Path(sys.argv[1]).resolve()
if source.name == "sgemm_gemmini_dma":
    filename, first, size = "kernel.cpp", 0xc0000000, 128 * 128 * 2
elif source.name == "flash_attention":
    filename, first, size = "kernel.gemmini.cpp", 0xd6000000, 64 * 64 * 4
else:
    raise ValueError("Expected one of the two small Virgo kernel directories")
work = source.with_name(source.name + "-readback")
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
    signal = "if (task_id == 0) { " + signal + " }"
kernel.write_text(code.replace("MARK_END();", "MARK_END();\n    " + signal))
(work / "readback.mk").write_text(
    f"VX_LDFLAGS += -Wl,--defsym=begin_signature={first:#x},--defsym=end_signature={first + size:#x}\n"
)
subprocess.run(["make", "-B", "-f", "Makefile", "-f", "readback.mk", "kernel.radiance.elf"],
               cwd=work, check=True)
