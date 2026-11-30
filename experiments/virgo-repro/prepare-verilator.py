"""Prepare a freshly generated Chipyard Verilator simulation file list (AE v1.0)."""

from pathlib import Path
import re
import sys

filelist = Path(sys.argv[1])
collateral = filelist.parent / "gen-collateral"
lines = filelist.read_text().splitlines()
packages = ["fpnew_pkg", "defs_div_sqrt_mvp", "cf_math_pkg", "VX_gpu_pkg", "VX_fpu_pkg"]
ordered = [str(collateral.resolve() / (package + ".sv")) for package in packages]
if not all(lines.count(path) == 1 for path in ordered):
    raise ValueError("Expected one generated file per Virgo package")
filelist.write_text("\n".join(ordered + [path for path in lines if path not in ordered]) + "\n")

# These edits affect diagnostic strings and trace formatting in Verilator 5.020.
for name in ["VX_cache_data.sv", "VX_cache_tags.sv"]:
    path = collateral / name
    path.write_text(path.read_text().replace("    `UNUSED_PARAM (INST_ID)\n", ""))
trace = collateral / "VX_trace.vh"
trace.write_text(trace.read_text().replace("task trace_ex_op(", "task automatic trace_ex_op("))

# The ROM uses the old global core ID CSR to index per-core MSIP registers.
# In these single-cluster configurations CORE_ID is the unique index 0..3.
rom = collateral / "TLROM.sv"
text = rom.read_text()
if text.lower().count("cc502573") == 1:
    rom.write_text(re.sub("cc502573", "cc202573", text, flags=re.IGNORECASE))
elif "cc202573" not in text.lower():
    raise ValueError("Unknown boot ROM encoding")

if "VirgoFlashConfig" in filelist.parent.name:
    # The generated FP32 DPU has two input lanes. Verilator checks names in
    # the unused four-lane FP16 generate arm before pruning it.
    tiles = list(collateral.glob("RadianceTile*.sv"))
    formats = [line.strip() for p in tiles for line in p.read_text().splitlines()
               if ".TENSOR_FP16(" in line]
    if not formats or any(line != ".TENSOR_FP16(0)" for line in formats):
        raise ValueError("Expected FP32 tiles for VirgoFlashConfig")
    dpu = collateral / "VX_tensor_dpu.sv"
    text = dpu.read_text()
    start = text.index("        if (FP16 != 0) begin")
    end = text.index("        end else begin", start)
    dpu.write_text(text[:start] + '        if (FP16 != 0) begin\n'
                   '            initial $fatal(1, "Expected FP32 DPU");\n' + text[end:])
