"""Generate register-only SIMT programs and validate every FP writeback."""
import csv
import ctypes
import hashlib
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys

fmaf = ctypes.CDLL("libm.so.6").fmaf
fmaf.argtypes = [ctypes.c_float] * 3
fmaf.restype = ctypes.c_float


def f32(value):
    return ctypes.c_float(value).value


def bits(value):
    return int.from_bytes(struct.pack("<f", value), "little")


def seed(case, warp, lane):
    if case == "csa64":
        dots = [((3 * k + lane) % 11 - 3) / 8 for k in range(7)] + [0]
        return [0] * 4 + dots + [0.75, -0.25, 0.375, 0.5]
    if case == "softmax":
        # The input spread keeps n=0 throughout stable_exp.h.
        logits = [((5 * k + lane) % 8) / 32 for k in range(8)]
        return [0] + logits + [1 / math.factorial(k) for k in range(7, 0, -1)]
    return [0, 1 + lane / 8, 2 + warp / 4, 0.5, 1] + [k + lane / 8 for k in range(5, 16)]


def workloads():
    for op in ("add", "mul", "fma", "div", "cvt", "max"):
        yield op, 1, [(op, 16 + i % 16, 1 + i % 15, 2, 3) for i in range(128)]
    yield "chain", 1, [("fma", 1, 1, 4, 3)] * 128
    yield "divchain", 1, [("div", 1, 1, 2, 0)] * 64
    yield "multi", 8, [("fma", 16 + i % 16, 1 + i % 15, 2, 3) for i in range(64)]
    yield "mixed", 1, [(op, 16 + i % 16, 1 + i % 15, 2, 3)
                       for i, op in enumerate(("add", "mul", "fma", "div", "cvt") * 32)]

    # Four independent partial sums, odd product rounded before the even FMA.
    ops = []
    for g in range(8):
        for k in range(8):
            ops.append(("max", 16 + k, 4 + (k + 3 * g) % 7, 11, 0))
        for k in range(4):
            ops.append(("mul", 24 + k, 17 + 2 * k, 12 + (2 * k + g + 1) % 4, 0))
        for k in range(4):
            ops.append(("fma", 28 + k, 16 + 2 * k, 12 + (2 * k + g) % 4, 24 + k))
        for k in range(4):
            ops.append(("add", k, k, 28 + k, 0))
    ops.extend([("add", 0, 0, 1, 0), ("add", 2, 2, 3, 0), ("add", 0, 0, 2, 0)])
    yield "csa64", 1, ops

    # Eight independent rows, one per hardware lane. Interleave Horner steps.
    ops = [("max", 16, 1, 2, 0)]
    ops.extend(("max", 16, 16, k, 0) for k in range(3, 9))
    ops.extend(("sub", 16 + k, k, 16, 0) for k in range(1, 9))
    for coeff in (10, 11, 12, 13, 14, 15, 15):
        for k in range(1, 9):
            ops.append(("fma", k, 9 if coeff == 10 else k, 16 + k, coeff))
    ops.extend(("add", 25, 0 if k == 1 else 25, k, 0) for k in range(1, 9))
    ops.append(("div", 26, 15, 25, 0))
    ops.extend(("mul", k, k, 26, 0) for k in range(1, 9))
    yield "softmax", 1, ops


def encode(op, rd, a, b, c):
    body = rd << 7 | a << 15
    if op == "fma":
        return c << 27 | b << 20 | body | 0x43
    fn = {"add": 0, "sub": 1, "mul": 2, "div": 3, "max": 5, "cvt": 24}[op]
    return (fn << 27 | (0 if op == "cvt" else b) << 20 |
            (op == "max") << 12 | body | 0x53)


def program(warps, ops):
    code = [warps << 20 | 0x93, 0x00c0807b]  # ADDI x1,x0,warps and START_WARP x1
    code.extend(encode(*op) for op in ops)
    code.append(0x00e0007b)  # END_WARP
    offset = 0x4000 - len(code) * 4
    code.append((offset & 0x7fe) << 20 | (offset & 0x800) << 9 | (offset & 0xff000) | 0x6f)
    return code


def reference(case, warp, ops):
    """Replay in program order. All comparisons include the high RV64 bits."""
    regs = [[f32(x) for x in seed(case, warp, l)] + [None] * 16 for l in range(8)]
    expected = []
    for op, rd, a, b, c in ops:
        values = 0
        for lane, rf in enumerate(regs):
            x, y = rf[a], rf[b]
            if op == "cvt":
                value = round(x)  # FCVT.W.S, RNE, positive inputs in range
            else:
                result = {"add": lambda: x + y, "sub": lambda: x - y,
                          "mul": lambda: x * y, "div": lambda: x / y,
                          "max": lambda: max(x, y), "fma": lambda: fmaf(x, y, rf[c])}
                rf[rd] = f32(result[op]())
                value = 0xffffffff00000000 | bits(rf[rd])
            values |= value << (64 * lane)
        expected.append(values)
    if case == "csa64":
        for lane, rf in enumerate(regs):
            inputs = seed(case, warp, lane)
            # All fixture products and sums are exactly representable dyadics.
            total = sum(max(0, inputs[4 + (h % 8 + 3 * (h // 8)) % 7]) *
                        inputs[12 + (h + h // 8) % 4] for h in range(64))
            assert total == rf[0]
    if case == "softmax":
        for lane, rf in enumerate(regs):
            exps = [math.exp(x) for x in seed(case, warp, lane)[1:9]]
            assert max(abs(rf[k + 1] - x / sum(exps)) for k, x in enumerate(exps)) < 1e-6
    return expected


def measure(out, case, warps, ops):
    work = out / case
    work.mkdir(exist_ok=True)
    code = program(warps, ops)
    seeds = [sum(bits(seed(case, w, l)[i]) << (32 * l) for l in range(8))
             for w in range(8) for i in range(16)]
    image = "".join(f"{word:08x}\n" for word in code)
    inputs = "".join(f"{word:064x}\n" for word in seeds)
    (work / "code.hex").write_text(image)
    (work / "seeds.hex").write_text(inputs)
    trace = work / "events.log"
    with trace.open("w") as log:
        subprocess.run([out / "obj/Vtb_simt_perf"], cwd=work, stdout=log, check=True)

    expected = [reference(case, w, ops) for w in range(warps)]
    pos = [0] * warps
    pending = {}
    starts, latencies = [], []
    blocked, waiting = [], []
    peak = end = last = 0
    for line in trace.read_text().splitlines():
        event, *args = line.split()
        if event == "S":
            t, w = map(int, args[:2])
            pc, insn = (int(x, 16) for x in args[2:])
            i = pos[w]
            assert pc == 0x80000008 + 4 * i and insn == code[i + 2], line
            op, rd, *_ = ops[i]
            tag = (w, int(op != "cvt"), rd)
            assert tag not in pending, ("duplicate destination", line)
            pending[tag] = t, i
            pos[w] += 1
            starts.append(t)
            peak = max(peak, len(pending))
        elif event == "W":
            last, w, fp, rd = map(int, args[:4])
            start, i = pending.pop((w, fp, rd))
            assert int(args[4], 16) == expected[w][i], (case, w, i, line, hex(expected[w][i]))
            latencies.append(last - start)
        elif event == "STALL":
            t, hazard, wb = map(int, args)
            assert hazard or wb, line
            blocked.append(t)
        elif event == "WAIT":
            waiting.append(int(args[0]))
        elif event == "END":
            end = int(args[0])
    assert pos == [len(ops)] * warps and not pending and end > last, (case, pos, pending)
    count = len(starts)
    span = last - starts[0]
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert min(gaps) > 0 and min(latencies) > 0
    # Each instruction contributes one outstanding operation for every interval
    # from its start edge up to (but excluding) its accepted writeback edge.
    return dict(case=case, warps=warps, operations=count, total_cycles=end,
                first_issue=starts[0], last_issue=starts[-1], last_write=last,
                fp_cycles=span, ops_per_cycle=count / span,
                min_issue_gap=min(gaps), mean_issue_gap=statistics.mean(gaps),
                latency_min=min(latencies), latency_mean=statistics.mean(latencies),
                latency_max=max(latencies), peak_inflight=peak,
                mean_inflight=sum(latencies) / span,
                no_fetch=sum(starts[0] <= t < last for t in waiting),
                issue_blocked=sum(starts[0] <= t < last for t in blocked),
                input_sha256=hashlib.sha256((image + inputs).encode()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    output = Path(sys.argv[1]).resolve()
    rows = [measure(output, *case) for case in workloads()]
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS {len(rows)} cases in {output}")
