"""Verify a matrix-fix microbenchmark archive and print steady-state slopes."""
import csv
import hashlib
import re
import sys
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_case(archive, access, width, loops):
    case = f"micro/bw{access}-{width}-{loops}"
    stem = f"bw{access}.1.sm_120a.ptx"

    def read(name):
        return archive.extractfile(f"{case}/{name}").read()

    def value(data, pattern):
        matches = re.findall(pattern, data, re.M)
        require(len(matches) == 1, f"{case}: {pattern!r}")
        return int(matches[0])

    components = 1 if access == 0 else 4
    lane_loads = 3072 * 8 * loops
    payload = lane_loads * (components * 4)
    log = read("simulation.log")
    require(f"access={access} sms=1 blocks=12 threads=256 loops={loops} payload_bytes={payload}\n".encode() in log, case)
    require(f"PASS 3072 output lanes and all {components} packed components\n".encode() in log, case)
    require(value(log, rb"^gpu_tot_issued_cta = (\d+)$") == 12, case)
    cycles = value(log, rb"^gpu_sim_cycle = (\d+)$")
    ptx = read(stem)
    opcode = [b"ld.volatile.shared.b32", b"ld.volatile.shared.v4.b32",
              b"ldmatrix.sync.aligned.m8n8.x4.shared.b16"][access]
    sites = [i for i, line in enumerate(ptx.splitlines(), 1) if line.lstrip().startswith(opcode + b" ")]
    require(len(sites) == 8, f"{case}: expected eight measured PTX sites")
    stats = read("gpgpu_inst_stats.txt")
    for i in sites:
        count = value(stats, rb"^" + re.escape(stem.encode()) + rb" " + str(i).encode() + rb" : (\d+)")
        require(count == 3072 * loops, f"{case}: dynamic count at line {i}")
    config = read("gpgpusim.config")
    require(value(config, rb"^-gpgpu_shmem_bytes_per_cycle (\d+)$") == 63, case)
    if width == "frozen":
        require(b"-gpgpu_shmem_ldmatrix_bytes_per_cycle " not in config, case)
    else:
        require(value(config, rb"^-gpgpu_shmem_ldmatrix_bytes_per_cycle (\d+)$") == width, case)
    hashes = [line.split()[0].decode() for line in read("identity.txt").splitlines()]
    require(len(hashes) == 3 and hashes[2] == hashlib.sha256(config).hexdigest(), case)
    if access == 2:
        require(hashes[0] == "7104ef5cf480fa97d30d22a781daf068a9a11c8cf02e963bb55a5df41f0cca8e", case)
    return cycles, lane_loads // 32, payload, ptx, hashes


def main(path):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["access", "matrix_B_per_cycle", "ordinary_B_per_cycle", "loops_low", "loops_high",
                     "cycles_low", "cycles_high", "delta_warp_loads", "delta_payload_B",
                     "cycles_per_warp_load", "payload_B_per_SM_cycle"])
    with tarfile.open(path) as archive:
        for access, name in enumerate(("scalar", "vector4", "ldmatrix.x4")):
            modules, binaries = set(), set()
            for width in (("frozen", 0, 63, 128, 256) if access == 2 else ("frozen", 128)):
                for lower, upper in ((4, 16), (128, 256)):
                    low = read_case(archive, access, width, lower)
                    high = read_case(archive, access, width, upper)
                    for case in (low, high):
                        modules.add(case[3])
                        binaries.add(case[4][0])
                    cycles, loads, payload = (high[i] - low[i] for i in range(3))
                    writer.writerow([name, width, 63, lower, upper, low[0], high[0], loads,
                                     payload, f"{cycles/loads:.6f}", f"{payload/cycles:.6f}"])
            require(len(modules) == len(binaries) == 1, f"{name}: all runs must use the same executable and PTX")


if __name__ == "__main__":
    main(sys.argv[1])
