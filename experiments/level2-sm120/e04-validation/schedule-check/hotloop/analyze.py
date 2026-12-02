"""Compare ordinary shared-load RAW pairs in the two hottest seed-713 PTX regions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
import re
import struct
import sys


# Expected lowerings for the five scalar consumers in these regions.
LOWERING = {
    "shl.b32": ("IMAD.SHL.U32",),
    "cvt.rn.f16x2.e4m3x2": ("F2FP.F16.E4M3.UNPACK_B",),
    "rcp.approx.ftz.f32": ("MUFU.RCP",),
    "prmt.b32": ("PRMT",),
    "fma.rn.ftz.f32": ("FFMA.FTZ",),
}


def kernel_text(cubin):
    """Read the one SM120 kernel text section from the 64-bit little-endian ELF."""
    data = cubin.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"Unsupported ELF in {cubin}")
    offset, = struct.unpack_from("<Q", data, 40)
    stride, count, names_index = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + n * stride)
                for n in range(count)]
    names = sections[names_index]
    table = data[names[4]:names[4] + names[5]]
    section, = [s for s in sections if table[s[0]:].startswith(b".text._Z33sparse_mla_")]
    return data[section[4]:section[4] + section[5]]


def decode_guide(guide):
    line = None
    rows = {}
    labels = set()
    pending_label = False
    line_pcs = defaultdict(list)
    text = guide.read_text().split(".text._Z33sparse_mla_prefill_mg_dual")[-1]
    for row in text.splitlines():
        marker = re.search(r'File "guide.input.ptx", line (\d+)', row)
        if marker:
            line = int(marker[1])
        if re.match(r"^\s*\.[^\s]+:\s*$", row):
            pending_label = True
        instruction = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?);", row)
        if instruction:
            pc = int(instruction[1], 16)
            if pending_label:
                labels.add(pc)
                pending_label = False
            rows[pc] = instruction[2].strip()
            line_pcs[line].append(pc)
    return rows, line_pcs, labels


def window_status(instructions, register):
    """Reject control transfers and conservative overlaps with implicit register groups."""
    target = int(register[1:])
    for asm in instructions:
        op, _, args = re.sub(r"^@\S+\s+", "", asm).partition(" ")
        if op.split(".")[0] in {"BRA", "BRX", "CALL", "RET", "EXIT", "BSSY", "BSYNC"}:
            return "crosses-control"
        registers = [int(r) for r in re.findall(r"\bR(\d+)\b", args)]
        if target in registers:
            return "earlier-register-touch"
        if op.startswith(("HMMA.", "QMMA.")) and any(r < target <= r + 3 for r in registers):
            return "possible-implicit-register"
        if op.startswith(("LDSM.", "LDS.128", "LDS.64", "IMAD.WIDE.")) and registers:
            width = 4 if op.startswith(("LDSM.", "LDS.128")) else 2
            if registers[0] < target < registers[0] + width:
                return "possible-implicit-register"
        if ".U64." in op and target - 1 in registers:
            return "possible-implicit-register"
        if str(target - 1) in re.findall(r"\bR(\d+)\.64\b", args):
            return "possible-implicit-register"
    return "straight-line"


def hardware_counts(profile):
    open_profile = gzip.open if profile.suffix == ".gz" else open
    with open_profile(profile, "rt") as source:
        next(source)  # The CSV starts with a kernel-identification record.
        rows = list(csv.DictReader(source))
    base = int(rows[0]["Address"], 16)
    return {int(row["Address"], 16) - base: row for row in rows}


def schedule_records(run):
    schedule, = (run / "sass_ptxline").glob("ptx_sched_*.txt")
    for row in schedule.read_text().splitlines():
        item = re.match(r"(\d+) orig=(\d+) src=\S+?:(\d+).*?\| (.*)", row)
        if item:
            yield int(item[1]), int(item[2]), int(item[3]), item[4]


def read_schedule(run):
    return {index: (line, asm) for index, _, line, asm in schedule_records(run)}


def compare(run, native, profile, candidate):
    counts = Counter()
    stats = (run / "gpgpu_inst_stats.txt").read_text().splitlines()
    module, = {row.split()[0] for row in stats[1:]}
    for row in stats[1:]:
        _, line, _, count, *_ = row.split()
        counts[int(line)] += int(count)
    source = run / module
    labels = {}
    label = "entry"
    for line, asm in enumerate(source.read_text().splitlines(), 1):
        marker = re.match(r"^\s*(\$\w+):", asm)
        if marker:
            label = marker[1]
        labels[line] = label
    totals = Counter()
    for line, count in counts.items():
        totals[labels[line]] += count
    hottest = dict(totals.most_common(2))
    print(f"line count {sum(counts.values())}, hottest {hottest}", file=sys.stderr)

    code = kernel_text(native)
    if kernel_text(source.with_name("guide.cubin")) != code:
        raise ValueError("Guide text differs from the production kernel")
    print(f".text {len(code)} bytes, SHA256 {hashlib.sha256(code).hexdigest()}", file=sys.stderr)
    sass, pcs, _ = decode_guide(source.with_name("guide.sass"))
    if set(sass) != set(range(0, len(code), 16)):
        raise ValueError("Missing SASS PC in guide disassembly")

    hardware = hardware_counts(profile)
    if set(sass) != set(hardware):
        raise ValueError("Hardware PC set differs from the guide")

    slots = read_schedule(run)
    candidate_slots = read_schedule(candidate)
    candidate_index = {line: index for index, (line, _) in candidate_slots.items()}
    for index, (line, load) in sorted(slots.items()):
        match = re.match(r"ld\.shared\.b(?:8|16|32) (%\w+),", load)
        if not match or labels[line] not in hottest or not counts[line]:
            continue
        ptxreg = re.compile(re.escape(match[1]) + r"\b")
        use_index = next(j for j in sorted(slots) if j > index and ptxreg.search(slots[j][1]))
        use_line, use = slots[use_index]
        if not ptxreg.search(use.split(",", 1)[1]):
            raise ValueError(f"First PTX mention overwrites load at line {line}")
        load_pc, = [pc for pc in pcs[line] if sass[pc].split()[0].split(".")[0] == "LDS"]
        use_pc, = [pc for pc in pcs[use_line] if sass[pc].split()[0] in LOWERING[use.split()[0]]]
        reg = re.match(r"\S+ (R\d+),", sass[load_pc])[1]
        if use_pc <= load_pc or not re.search(r"\b" + reg + r"\b", sass[use_pc].split(",", 1)[1]):
            raise ValueError(f"Missing physical register dependence at line {line}")
        middle = [sass[pc] for pc in range(load_pc + 16, use_pc, 16)]
        status = window_status(middle, reg)
        new_load = candidate_index[line]
        new_use = next(j for j in sorted(candidate_slots)
                       if j > new_load and ptxreg.search(candidate_slots[j][1]))
        if candidate_slots[new_load] != (line, load) or candidate_slots[new_use] != (use_line, use):
            raise ValueError(f"Candidate producer or first consumer differs at line {line}")
        hw_counts = []
        for pc in (load_pc, use_pc):
            row = hardware[pc]
            if sass[pc].replace(".reuse", "") != row["Source"].strip():
                raise ValueError(f"Hardware instruction differs at PC {pc:#x}")
            hw_counts.extend((row["inst_executed"], row["thread_inst_executed_true"]))
        yield (labels[line], counts[line], line, use_line, load, use, index, use_index,
               use_index - index, hex(load_pc), hex(use_pc), sass[load_pc], sass[use_pc],
               (use_pc - load_pc) // 16 if status == "straight-line" else "", status, *hw_counts,
               new_load, new_use, new_use - new_load)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("native_cubin", type=Path)
    parser.add_argument("hardware_source", type=Path)
    parser.add_argument("candidate_run", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("region", "sim_line_count", "load_line", "use_line", "ptx_load", "ptx_use",
                     "load_slot", "use_slot", "ptx_distance", "load_pc", "use_pc", "sass_load",
                     "sass_use", "sass_distance", "status", "hw_load_warps", "hw_load_true_lanes",
                     "hw_use_warps", "hw_use_true_lanes", "candidate_load_slot",
                     "candidate_use_slot", "candidate_ptx_distance"))
    writer.writerows(compare(args.run, args.native_cubin, args.hardware_source, args.candidate_run))
