"""Verify two isolated E5 launchers against the released captures and paper counter."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
CASES = {"rmsnorm": (1, "_llama3_layer_rmsnorm_tile", 256),
         "gqa": (3, "_llama3_gqa_attn_fwd_qkv_tiled", 128)}
BUILDS = {"historical": "paper_artifact", "pinned": "pinned_upstream",
          "original": "pr26_nominal", "final": "pr26_nominal", "matched": "candidate_matpool"}


def hashes(path):
    return {Path(name).name: digest for digest, name in
            (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(evidence, arm, case, source, reference, build):
    launch, kernel, ctas = CASES[case]
    executable = f"{kernel}_launch{launch}"
    run = evidence / f"e5-{'original' if arm == 'final' else arm}-{case}"
    seen = hashes(run / "identity.sha256")
    required = [executable] + [executable + "_kernel." + ext for ext in ("fatbin", "ptx", "cubin")]
    required += [name for name in source if name.startswith(executable + "_arg") and name.endswith(".bin")]
    if any(seen[name] != source[name] for name in required):
        raise ValueError(f"Different capture in {run}")
    for filename, field in (("libcudart.so.12", "runtime_sha256"),
                            ("config_ampere_islip.icnt", "icnt_sha256"),
                            ("sass_primary_hints.rules", "hints_sha256")):
        if seen[filename] != build[field]:
            raise ValueError(f"Incorrect {filename} in {run}")
    cfg = run / "gpgpusim.config"
    clocks, = re.findall(r"^-gpgpu_clock_domains (\S+)$", cfg.read_text(), re.M)
    expected = "2895:2895:2317:13801" if arm == "matched" else "1800:1800:1800:14001"
    if digest(cfg) != seen[cfg.name] or clocks != expected:
        raise ValueError(f"Incorrect configuration in {run}")
    # Restore the distributed clock tuple and compare the complete configuration.
    distributed = cfg.read_bytes().replace(f"-gpgpu_clock_domains {clocks}".encode(),
                                            f"-gpgpu_clock_domains {build['clocks_mhz']}".encode())
    if hashlib.sha256(distributed).hexdigest() != build["config_sha256"]:
        raise ValueError(f"Extra preset change in {run}")
    with gzip.open(run / "simulation.log.gz", "rt") as f:
        log = f.read()
    actual_kernel, = re.findall(r"^kernel_name = (\S+)\s*$", log, re.M)
    blocks, = re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M)
    elements, = re.findall(r"Validation PASSED for arg\[\d+\]: all (\d+) elements match", log)
    if actual_kernel != kernel or int(blocks) != ctas or int(elements) != 1_048_576 or "Validation FAILED" in log:
        raise ValueError(f"Geometry or FP16 check failed in {run}")
    total, = re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M)
    active = re.findall(r"^gpu_kernel_sim_cycle\[1\] = (\d+)$", log, re.M)
    if len(active) != (0 if arm == "historical" else 1):
        raise ValueError(f"Unexpected cycle counters in {run}")
    wall = float((run / "wall.txt").read_text())
    if not 0 < wall <= 600:
        raise ValueError(f"Exceeded per-run budget in {run}")
    hw = float(reference["sm_cycles"])
    paper_error = "" if arm == "matched" else f"{100 * abs(int(total) / hw - 1):.6f}"
    return (case, arm, clocks, hw, reference["duration_us"], int(total), active[0] if active else "",
            f"{int(total) / int(clocks.split(':')[0]):.6f}", paper_error,
            elements, wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    source = hashes(args.evidence / "archive-inputs.sha256")
    hardware = args.evidence / "author-prefill.csv"
    if digest(hardware) != source["summary.csv"]:
        raise ValueError("Hardware references differ from the published archive")
    with hardware.open() as f:
        refs = {int(r["launch_id"]): r for r in csv.DictReader(f)}
    with (HERE.parent / "rtx5090-paper/builds.csv").open() as f:
        builds = {r["name"]: r for r in csv.DictReader(f)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("case revision core_icnt_l2_dram_mhz hardware_cycles hardware_us total_cycles "
                    "active_cycles total_us paper_cycle_ape_pct fp16_checked wall_s".split())
    for case, (launch, _, _) in CASES.items():
        for arm, build in BUILDS.items():
            writer.writerow(row(args.evidence, arm, case, source, refs[launch], builds[build]))


if __name__ == "__main__":
    main()
