"""Audit the machine instructions and accumulator registers in the measured image."""
import csv
import gzip
from pathlib import Path
import re
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
sass = gzip.decompress((root / "sass.txt.gz").read_bytes()).decode()
assert "arch = sm_120a" in sass
instructions = {}
for symbol, body in re.findall(r"Function : (\S+)\s+(.*?)(?=Function :|\Z)", sass, re.S):
    instructions[symbol] = re.findall(
        r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+) ([^;\n]*);", body)
rows = []
def verify(probe, prefix, opcode, count=None, streams=None, feedback=None):
    symbols = [s for s in instructions if s.startswith(prefix)]
    assert len(symbols) == 1, prefix
    operands = [args for op, args in instructions[symbols[0]] if op == opcode]
    assert operands and (count is None or len(operands) == count), (probe, opcode, len(operands))
    registers = ""
    if streams is not None:
        edges = []
        for args in operands:
            regs = [r.strip().split(".")[0] for r in args.split(",")]
            edges.append((regs[feedback], regs[0]))
        # Trace each independent register chain through one loop iteration,
        # including a register rename at the head/tail of the IMAD loop.
        groups = []
        for src, dst in edges:
            group = {src, dst}
            remaining = []
            for previous in groups:
                if group & previous:
                    group.update(previous)
                else:
                    remaining.append(previous)
            groups = remaining + [group]
        assert len(groups) == streams
        for group in groups:
            chain = [(a, b) for a, b in edges if a in group]
            assert len(chain) == 8
            assert all(chain[i][1] == chain[(i+1)%8][0] for i in range(8))
        registers = " ".join("/".join(sorted(group)) for group in groups)
    rows.append([probe, opcode, len(operands), registers])

ops = ["OMMA.SF.16864.F32.E2M1.E2M1.E8", "QMMA.16832.F32.E4M3.E4M3", "HMMA.16816.F32.BF16", "FFMA", "IMAD"]
for op_id, (case, op) in enumerate(zip(("fp4", "fp8", "bf16", "ffma", "imad"), ops)):
    for streams, mode in ((1, "dep"), (4, "ind")):
        verify(f"{case}_{mode}", f"_Z7computeIL2Op{op_id}ELi{streams}E", op, 8*streams,
               streams, 3 if op_id < 3 else 1)
for stride, width in ((1, 1), (2, 1), (8, 1), (32, 1), (1, 4)):
    name = f"shared_stride{stride}" if width == 1 else "shared_v4"
    verify(name, f"_Z12shared_readsILi{stride}ELi{width}E", "LDS" if width == 1 else "LDS.128", 8)
for case, bypass, op in (("l1_ca_16KiB", 0, "LDG.E.STRONG.SM"), ("l2_cg_4MiB", 1, "LDG.E.STRONG.GPU")):
    verify(case, f"_Z5chaseILb{bypass}E", op)
for copy, case in ((0, "barrier_only"), (1, "bulk_448B")):
    prefix = f"_Z4bulkILb{copy}E"
    verify(case, prefix, "SYNCS.PHASECHK.TRANS64.TRYWAIT")
    if copy:
        verify(case, prefix, "UBLKCP.S.G", 1)
verify("dram_copy", "_Z11stream_copy", "LDG.E.128", 1)
verify("dram_copy", "_Z11stream_copy", "STG.E.128", 1)
with (root / "sass-audit.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["probe", "opcode", "static_kernel_count", "feedback_destination_registers"])
    writer.writerows(rows)
