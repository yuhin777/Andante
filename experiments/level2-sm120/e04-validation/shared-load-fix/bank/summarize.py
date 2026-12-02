"""Read the two probe result directories and verify each one-warp case."""
import csv
from pathlib import Path
import re
import sys


def counter(log, name):
    values = re.findall(rf"^{name} = (\d+)$", log, re.MULTILINE)
    if len(values) != 1:
        raise ValueError(f"Expected one value for {name}, found {len(values)}")
    return int(values[0])


def main(directories):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "case", "stride_words", "mask_hex", "repeats",
                     "active_lane_loads", "kernel_cycles", "shared_bank_stall_count"])
    for path in map(Path, directories):
        for name, stride, mask in [
            ("contiguous", 1, 0xffffffff), ("broadcast", 0, 0xffffffff),
            ("conflict", 32, 0xffffffff), ("two_lanes", 32, 0x80000001),
            ("empty", 32, 0),
        ]:
            for repeats in [1, 9]:
                log = (path / f"{name}-{repeats}.log").read_text()
                active_loads = bin(mask).count("1") * repeats
                passed = f"PASS 32 lanes stride={stride} mask={mask:08x} repeats={repeats}"
                if (passed not in log.splitlines() or counter(log, "gpu_tot_issued_cta") != 1
                        or counter(log, "gpgpu_n_shmem_insn") != 64 + active_loads):
                    raise ValueError(f"Unexpected load count, CTA count or output in {path}/{name}")
                writer.writerow([path.name, name, stride, f"{mask:08x}", repeats,
                                 active_loads, counter(log, "gpu_sim_cycle"),
                                 counter(log, "gpgpu_n_shmem_bkconflict")])


if __name__ == "__main__":
    main(sys.argv[1:])
