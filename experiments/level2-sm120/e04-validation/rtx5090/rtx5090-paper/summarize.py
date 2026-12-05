"""Read the original logs; require the recorded binary, inputs and launch geometry."""
import argparse
import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", help="one or more directories created by replay.sh")
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
with (ROOT / "inputs.csv").open() as src:
    inputs = {r["capture_path"]: r["sha256"] for r in csv.DictReader(src)}
with (ROOT / "builds.csv").open() as src:
    builds = {(r["runtime_sha256"], r["config_sha256"]): r for r in csv.DictReader(src)}
cases = {"m1760_n16_k1760": (28160, 28), "m3072_n16_k1024": (49152, 48),
         "m2048_n128_k2048": (262144, 64)}
rows = []
for run in map(Path, args.runs):
    hashes = {}
    for line in (run / "identity.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        hashes[Path(path).name] = digest
    shape = next(s for s in cases if run.name.endswith(s))
    elems, blocks = cases[shape]
    cfg_hash = hashlib.sha256((run / "gpgpusim.config").read_bytes()).hexdigest()
    build = builds[hashes["libcudart.so.12"], cfg_hash]
    assert hashes["gpgpusim.config"] == cfg_hash
    for filename, key in [("config_ampere_islip.icnt", "icnt_sha256"),
                          ("sass_primary_hints.rules", "hints_sha256")]:
        assert hashlib.sha256((run / filename).read_bytes()).hexdigest() == hashes[filename] == build[key]
    for path, digest in inputs.items():
        if path.startswith(shape + "/") and not path.endswith("_harness.cu"):
            assert hashes[Path(path).name] == digest
    log = (run / "simulation.log").read_text()
    assert re.findall(r"^kernel_name = (\S+)\s*$", log, re.M) == ["kernel_tma_gemm"]
    assert re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M) == [str(blocks)]
    assert log.count(f"Validation PASSED for arg[2]: all {elems} elements match") == 1
    assert "Validation FAILED" not in log
    total, = re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M)
    active = re.findall(r"^gpu_kernel_sim_cycle\[1\] = (\d+)$", log, re.M)
    assert len(active) == (0 if build["name"] == "paper_artifact" else 1)
    wall = float((run / "wall.txt").read_text().strip())
    assert 0 < wall <= 600
    rows.append([shape, build["name"], active[0] if active else "", total, blocks, elems, wall])
assert len(rows) == len(builds) * len(cases) and len({(r[0], r[1]) for r in rows}) == len(rows)
with args.out.open("w", newline="") as dest:
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow(["shape", "build", "kernel_active_cycles", "whole_sim_cycles",
                     "ctas", "validated_fp16", "wall_s"])
    writer.writerows(sorted(rows))
