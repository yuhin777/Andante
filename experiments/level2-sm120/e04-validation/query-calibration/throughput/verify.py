"""Validate one-SM calibration payloads and report matched long-loop slopes."""
import csv
from pathlib import Path
import runpy
import sys
import tarfile

HERE = Path(__file__).resolve().parent
E4 = HERE.parents[1]
read_case = runpy.run_path(str(E4 / "matrix-fix/summarize-bandwidth.py"))["read_case"]
baseline = E4 / "shared-load-fix/results/preset-loads.tar.gz"
variants = {
    "a8fe4d8": (baseline, {}),
    "scalar23": (HERE / "results/scalar23.tar.gz", {"-gpgpu_smem_scalar_word_latency": "23"}),
    "scalar23-v4-32": (HERE / "results/v4-32.tar.gz", {
        "-gpgpu_smem_scalar_word_latency": "23", "-gpgpu_smem_v4_word_latency": "32"}),
}


def options(archive, op, loops):
    f = archive.extractfile(f"micro/bw{op}-128-{loops}/gpgpusim.config")
    return dict(line.split(maxsplit=1) for line in f.read().decode().splitlines()
                if line.startswith("-"))


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["revision", "access", "cycles_128", "cycles_256", "B_per_SM_cycle_slope",
                     "B_per_SM_cycle_256", "slope_delta_vs_baseline_pct"])
    with tarfile.open(baseline) as ref:
        for label, (path, extra) in variants.items():
            with tarfile.open(path) as run:
                for op, name in enumerate(("scalar", "vector4", "ldmatrix.x4")):
                    cycles, ref_cycles, payload = [], [], []
                    for loops in (128, 256):
                        sample = read_case(run, op, 128, loops)
                        old = read_case(ref, op, 128, loops)
                        if (sample[1:4] != old[1:4] or sample[4][0] != old[4][0] or
                                options(run, op, loops) != {**options(ref, op, loops), **extra}):
                            raise ValueError(f"Workload or preset mismatch: {label}/{op}/{loops}")
                        cycles.append(sample[0])
                        ref_cycles.append(old[0])
                        payload.append(sample[2])
                    span = cycles[1] - cycles[0]
                    slope = (payload[1] - payload[0]) / span
                    delta = ((ref_cycles[1] - ref_cycles[0]) / span - 1) * 100
                    writer.writerow([label, name, *cycles, f"{slope:.4f}",
                                     f"{payload[1] / cycles[1]:.4f}", f"{delta:.3f}"])


if __name__ == "__main__":
    main()
