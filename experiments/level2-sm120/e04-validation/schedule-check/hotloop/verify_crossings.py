"""Verify every relative-order change between the tensor-only and combined schedules."""
import argparse
import csv
from pathlib import Path
import re
import sys

from analyze import decode_guide, schedule_records


# All instruction families encountered strictly inside these production intervals.
# Fail if the interval contains an unreviewed instruction or any SASS label.
INTERIOR = {"F2FP", "FMUL", "IADD", "IMAD", "LDS", "LDSM", "LOP3", "MUFU",
            "PRMT", "QMMA", "STS"}
ENDPOINT = {"ld.shared.b32": "LDS", "prmt.b32": "PRMT", "rcp.approx.ftz.f32": "MUFU.RCP"}


def crossed_pairs(control, combined):
    before = {orig: (slot, line, asm) for slot, orig, line, asm in schedule_records(control)}
    after = {orig: (slot, line, asm) for slot, orig, line, asm in schedule_records(combined)}
    if before.keys() != after.keys() or any(before[k][1:] != after[k][1:] for k in before):
        raise ValueError("Different instruction populations")
    original = sorted(before, key=lambda k: before[k][0])
    final = sorted(after, key=lambda k: after[k][0])
    for slot, load in enumerate(final):
        old = original.index(load, slot)
        for crossed in original[slot:old]:
            yield load, crossed, before, after
        original.insert(slot, original.pop(old))


def verify(control, combined, guide):
    instructions, line_pcs, labels = decode_guide(guide)
    for load, crossed, before, after in crossed_pairs(control, combined):
        load_slot, load_line, load_asm = before[load]
        reg_slot, reg_line, reg_asm = before[crossed]
        if load_asm.split()[0] != "ld.shared.b32" or reg_asm.split()[0] not in ("prmt.b32", "rcp.approx.ftz.f32"):
            raise ValueError(f"Unexpected reversal at PTX lines {load_line} and {reg_line}")

        def mapped_pc(line, asm):
            expected = ENDPOINT[asm.split()[0]]
            pc, = [n for n in line_pcs[line] if instructions[n].split()[0] == expected]
            return pc

        first, last = mapped_pc(load_line, load_asm), mapped_pc(reg_line, reg_asm)
        interior = range(first + 16, last, 16)
        if last <= first or any(pc in labels for pc in range(first + 16, last + 16, 16)):
            raise ValueError(f"Reversed native order or intervening label at {first:#x}")
        for pc in interior:
            op = re.sub(r"^@\S+\s+", "", instructions[pc]).split()[0].split(".")[0]
            if op not in INTERIOR:
                raise ValueError(f"Unreviewed native instruction at {pc:#x}")
        yield (load_line, reg_line, load_asm.split()[0], reg_asm.split()[0], load_slot, reg_slot,
               after[load][0], after[crossed][0], hex(first), hex(last))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensor_only", type=Path)
    parser.add_argument("combined", type=Path)
    parser.add_argument("guide_sass", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("load_line", "crossed_line", "load_opcode", "crossed_opcode",
                     "tensor_only_load_slot", "tensor_only_crossed_slot", "combined_load_slot",
                     "combined_crossed_slot", "load_pc", "crossed_pc"))
    writer.writerows(verify(args.tensor_only, args.combined, args.guide_sass))
