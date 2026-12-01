"""Verify archived simulator records and print the per-configuration loop slopes."""

import csv
import hashlib
import re
import sys
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def single_stat(log, name):
    matches = re.findall(rf"^{re.escape(name)} = (\d+)\s*$", log, re.MULTILINE)
    require(len(matches) == 1, f"Expected one {name}")
    return int(matches[0])


def read_case(archive, model, budget, loops):
    prefix = f"simulation/{model}-{budget}-{loops}/"

    def read(name):
        return archive.extractfile(prefix + name).read()

    log = read("simulation.log").decode()
    require("PASS 3072 output lanes and all 4 packed components" in log, prefix)
    require("CTA/core = 5, limited by: regs" in log, prefix)
    require(single_stat(log, "gpu_tot_issued_cta") == 12, prefix)
    # 12 CTAs, 8 warps/CTA, 8 matrix loads/warp/iteration, 512 B/load.
    expected_warps = 12 * 8 * 8 * loops
    payload = expected_warps * 512
    require(f"access=2 sms=1 blocks=12 threads=256 loops={loops} payload_bytes={payload}" in log, prefix)
    ptx = read("bw2.1.sm_120a.ptx")
    sites = {i for i, line in enumerate(ptx.splitlines(), 1)
             if line.lstrip().startswith(b"ldmatrix.sync.aligned.m8n8.x4.shared.b16 ")}
    require(len(sites) == 8, prefix)
    statistics = read("gpgpu_inst_stats.txt").decode()
    counts = {int(line): int(count) for line, count in
              re.findall(r"^bw2\.1\.sm_120a\.ptx (\d+) : (\d+)", statistics, re.MULTILINE)}
    for line in sites:
        require(counts[line] == 3072 * loops, prefix + f"line {line}")
    config = read("gpgpusim.config")
    identity = read("identity.txt").decode().splitlines()
    require(identity[2] == "b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd", prefix)
    require(identity[3].split()[0] == "7104ef5cf480fa97d30d22a781daf068a9a11c8cf02e963bb55a5df41f0cca8e", prefix)
    require(identity[5].split()[0] == hashlib.sha256(config).hexdigest(), prefix)
    budget_option = f"-gpgpu_shmem_bytes_per_cycle {budget}".encode()
    require(config.splitlines().count(budget_option) == 1, prefix)
    return {
        "cycles": single_stat(log, "gpu_sim_cycle"),
        "payload": payload,
        "warps": expected_warps,
        "normalized_config": config.replace(budget_option + b"\n", b"-gpgpu_shmem_bytes_per_cycle BUDGET\n"),
        "ptx": ptx,
    }


def main(path):
    models = {"upstream": (0, 63, 128), "patched": (0, 63, 128), "handshake": (0,)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "budget_B_per_cycle", "loops_low", "loops_high",
                     "cycles_low", "cycles_high", "delta_matrix_warp_loads",
                     "delta_payload_B", "cycles_per_matrix_warp_load", "payload_B_per_SM_cycle"])
    configs = set()
    modules = set()
    with tarfile.open(path, "r:gz") as archive:
        for model, budgets in models.items():
            for budget in budgets:
                for lower, upper in ((4, 16), (128, 256)):
                    low = read_case(archive, model, budget, lower)
                    high = read_case(archive, model, budget, upper)
                    for case in (low, high):
                        configs.add(case["normalized_config"])
                        modules.add(case["ptx"])
                    delta_cycles = high["cycles"] - low["cycles"]
                    delta_warps = high["warps"] - low["warps"]
                    delta_bytes = high["payload"] - low["payload"]
                    writer.writerow([model, budget, lower, upper, low["cycles"], high["cycles"],
                                     delta_warps, delta_bytes, f"{delta_cycles / delta_warps:.6f}",
                                     f"{delta_bytes / delta_cycles:.6f}"])
    require(len(configs) == len(modules) == 1, "Different PTX or non-budget simulator settings")


if __name__ == "__main__":
    main(sys.argv[1])
