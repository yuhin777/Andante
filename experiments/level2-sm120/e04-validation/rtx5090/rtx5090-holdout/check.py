"""Regenerate frozen predictions, verify both native series and score the holdout."""
import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import struct
import sys


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bf16(sim, reference, reference_hash, count):
    if digest(reference) != reference_hash:
        raise ValueError(f"Reference BF16 identity differs in {reference}")
    # Expand little-endian BF16 values by placing their bits in a float's high half.
    lookup = struct.unpack("<65536f", b"".join(struct.pack("<I", i << 16) for i in range(65536)))
    actual, expected = (array("H", p.read_bytes()) for p in (sim, reference))
    if len(actual) != count or len(expected) != count:
        raise ValueError(f"Unexpected BF16 length in {sim}")
    if sys.byteorder != "little":
        actual.byteswap()
        expected.byteswap()
    error_squared = reference_squared = 0.0
    unequal = 0
    for left, right in zip(actual, expected):
        x, y = lookup[left], lookup[right]
        if not (math.isfinite(x) and math.isfinite(y)) or abs(x - y) > 0.005 + 0.03 * abs(y):
            raise ValueError(f"BF16 element check failed in {sim}")
        error_squared += (x - y) ** 2
        reference_squared += y * y
        unequal += left != right
    if error_squared and error_squared >= 0.05 ** 2 * reference_squared:
        raise ValueError(f"BF16 relative RMS check failed in {sim}")
    return unequal


def check_case(directory, refs, rows, config_sha, bf16_reference):
    case = directory / f"q{rows}"
    reference = directory / "reference" / f"q{rows}" / "lse.bin"
    if digest(reference) != refs["lse"]:
        raise ValueError(f"Reference LSE identity differs for {rows} rows")
    config = case / "gpgpusim.config"
    if digest(config) != config_sha:
        raise ValueError(f"Configuration differs for {rows} rows")
    clocks, = re.findall(r"^-gpgpu_clock_domains (\S+)$", config.read_text(), re.M)
    core = float(clocks.split(":")[0])
    log = (case / "result.txt").read_text()
    cycles, = re.findall(r"^gpu_kernel_sim_cycle\[1\] = (\d+)$", log, re.M)
    ctas, = re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M)
    prefix = "First query" if rows == 1 else f"First {rows} queries"
    pass_line = ("PASS all 64 heads of the first query" if rows == 1 else
                 f"PASS all 64 heads of each of the first {rows} queries")
    elements, unequal, max_abs, rms, outside = re.search(
        rf"^{prefix} BF16 elements=(\d+) unequal_bits=(\d+) "
        r"max_abs=(\S+) relative_rms=(\S+) outside_tolerance=(\d+)$", log, re.M
    ).groups()
    if (int(ctas) != 2 * rows or int(elements) != rows * 64 * 512 or int(outside) != 0
        or not (0 <= float(rms) < 0.05) or pass_line not in log):
        raise ValueError(f"Simulation BF16 check failed for {rows} rows")
    hashes = {name: value for value, name in
              (line.split() for line in (case / "outputs.sha256").read_text().splitlines())}
    sim_bf16 = case / "bf16.bin"
    if bf16_reference is not None or sim_bf16.exists():
        if digest(sim_bf16) != hashes["bf16.bin"]:
            raise ValueError(f"Simulated BF16 identity differs for {rows} rows")
    if bf16_reference is not None:
        expected = bf16_reference / f"ref-q{rows}" / "bf16.bin"
        if verify_bf16(sim_bf16, expected, refs["bf16"], int(elements)) != int(unequal):
            raise ValueError(f"BF16 bit mismatch count differs for {rows} rows")
    sim_lse = case / "lse.bin"
    if digest(sim_lse) != hashes["lse.bin"]:
        raise ValueError(f"Simulated LSE identity differs for {rows} rows")
    a, b = (struct.unpack(f"<{rows*64}f", p.read_bytes()) for p in (sim_lse, reference))
    if not all(map(math.isfinite, (*a, *b))):
        raise ValueError(f"Nonfinite LSE for {rows} rows")
    error = max(abs(x-y) for x, y in zip(a, b))
    if error > 1e-5:
        raise ValueError(f"LSE error {error} exceeds 1e-5 for {rows} rows")
    return dict(rows=rows, ctas=int(ctas), kernel_cycles=int(cycles), sim_us=int(cycles)/core,
                bf16_elements=int(elements), bf16_unequal=int(unequal), bf16_max_abs=float(max_abs),
                bf16_relative_rms=float(rms), bf16_outside_tolerance=int(outside),
                lse_elements=len(a), lse_max_abs=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("config_sha256")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--fixture", type=Path,
                        help="Sealed fixture manifest (default: EVIDENCE/seed-92741/manifest.json)")
    parser.add_argument("--bf16-reference", type=Path,
                        help="Recheck retained simulator BF16 bytes against this fixture's untimed arrays")
    args = parser.parse_args()
    fixture = args.fixture or args.evidence / "seed-92741" / "manifest.json"
    if args.fixture is None and digest(fixture) != "1525ea46e4ad7d1b5c319a2e9a68ad80ff228c6c704580cd3cd0e521e4e0eef6":
        raise ValueError("Default fixture differs from the frozen seed-92741 manifest")
    refs = json.loads(fixture.read_text())["native_references"]
    rows = sorted(int(label.removeprefix("q")) for label in refs)
    if len(rows) != 2 or not 1 <= rows[0] < rows[1] <= 1024:
        raise ValueError("Expected two distinct prefixes in the fixture")
    predictions = [check_case(args.evidence, refs[f"q{q}"], q, args.config_sha256,
                              args.bf16_reference) for q in rows]
    if not args.native:
        output = csv.DictWriter(sys.stdout, fieldnames=list(predictions[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(predictions)
        return
    native = args.evidence / "native"
    identity = json.loads((native / "identity.json").read_text())
    if (identity["captures"] != {f"q{q}": digest(fixture) for q in rows} or
        identity["device"].splitlines()[1].split(",")[0] != "NVIDIA GeForce RTX 5090" or
        identity["app"] != "ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a"):
        raise ValueError("Native workload identity differs")
    records = [json.loads(line) for line in (native / "blocks.jsonl").read_text().splitlines()]
    expected = [(b, q) for b in range(1, 22) for q in (rows if b % 2 else rows[::-1])]
    if [(r["block"], r["rows"]) for r in records] != expected:
        raise ValueError("Incomplete or incorrect native measurement order")
    activity = runpy.run_path(str(HERE.parent / "sparse" / "measure-prefix.py"))["activity"]
    for r in records:
        block = native / f'block-{r["block"]:02}-q{r["rows"]}'
        if activity((block / "trace.sqlite").resolve(), r["rows"]) != r["ns"]:
            raise ValueError(f"Nsight activities differ from the timing record for {block.name}")
        output = (block / "log.txt").read_text()
        if not ("PASS L2 sweep checksums" in output and "unequal_bits=0 " in output):
            raise ValueError(f"Native sweep or numerical check failed for {block.name}")
        if any(r[name] != value for name, value in refs[f'q{r["rows"]}'].items()):
            raise ValueError(f'Native output identity differs for block {r["block"]}, {r["rows"]} rows')
    score = runpy.run_path(str(HERE.parent / "score-prefix.py"))["score"]
    result = score({p["rows"]: p["sim_us"] for p in predictions}, records,
                   [rows], absolute_limit_pct=10)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(row["passed"] for row in result["cases"] + result["pairs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
