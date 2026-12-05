"""Validate fixed-work TMA controls and report the preregistered paired contrast."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import statistics

SIZES = (8192, 16384, 32768)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identities(path):
    entries = {}
    for line in path.read_text().splitlines():
        value, name = line.split(maxsplit=1)
        name = Path(name).name
        if name in entries:
            raise ValueError(f"{path}: duplicate identity for {name}")
        entries[name] = value
    return entries


def settings(path):
    result = {}
    for line in path.read_text().splitlines():
        setting = line.partition("#")[0].strip()
        if setting:
            key, value = setting.split(maxsplit=1)
            if key in result:
                raise ValueError(f"{path}: duplicate {key}")
            result[key] = value
    return result


def verify_arm(path, log, binary_sha, base_settings, arm):
    key_cap = "-gpgpu_tma_max_inflight"
    key_quota = "-gpgpu_tma_tx_quota"
    key_segment = "-gpgpu_tma_quota_segment_bytes"
    effective = {key_cap: "384" if arm == "384" else "1024",
                 key_quota: "48" if arm == "segment" else "0",
                 key_segment: "8192" if arm == "segment" else "0"}
    expected = {**base_settings, key_cap: effective[key_cap]}
    if arm == "segment":
        expected.update(effective)
    config = path / "gpgpusim.config"
    if settings(config) != expected:
        raise ValueError(f"{path}: configuration differs from its registered arm")
    for key, value in effective.items():
        if re.findall(rf"^{re.escape(key)}[ \t]+(\d+)[ \t]+#", log, re.M) != [value]:
            raise ValueError(f"{path}: effective simulator option differs for {key}")
    ids = identities(path / "identity.sha256")
    if ids.get("tma-probe") != binary_sha:
        raise ValueError(f"{path}: native and simulator images differ")
    runtimes = [v for k, v in ids.items() if k in ("libcudart.so.12", "libcuda.so.1")]
    if runtimes != ["7926b0a58042c94c2bfcbb125bb679d3aea42abba146ef9e05a8bc61f14ffc35"]:
        raise ValueError(f"{path}: unexpected simulator runtime")
    hashes = {"gpgpusim.config": digest(config),
              "config_ampere_islip.icnt": "3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c",
              "sass_primary_hints.rules": "bda6987e02e24341de168d71be45e123f43ca5067b38af0cba770431b00d77a0"}
    for name, expected_hash in hashes.items():
        if ids.get(name) != expected_hash or digest(path / name) != expected_hash:
            raise ValueError(f"{path}: unexpected {name} hash")


def counter(log, name):
    values = re.findall(r"^" + re.escape(name) + r" = (\d+)$", log, re.MULTILINE)
    if len(values) != 1:
        raise ValueError(f"Expected exactly one {name}")
    return int(values[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--tensor-map", action="store_true", help="Score the two preregistered tensor-map arms")
    args = parser.parse_args()
    root = args.results
    blocks = {}
    native_rows = csv.reader((root / "native/native.log").read_text().splitlines())
    for index, (label, block, position, size, cycles, verdict) in enumerate(native_rows):
        block, position, size = map(int, (block, position, size))
        if ((block, position) != divmod(index, 3) or int(cycles) <= 0 or
                label != "PROBE" or verdict != "PASS" or size != SIZES[(block + position) % 3]):
            raise ValueError("Unexpected native data or order")
        samples = blocks.setdefault(block, {})
        if size in samples:
            raise ValueError("Duplicate native launch")
        samples[size] = int(cycles)
    if sorted(blocks) != list(range(10)) or any(sorted(b) != list(SIZES) for b in blocks.values()):
        raise ValueError("Expected one warm-up and nine complete measured blocks")
    samples = [blocks[i] for i in range(1, 10)]
    differences = [b[32768] - b[8192] for b in samples]
    for size in SIZES:
        values = [b[size] for b in samples]
        print(f"Native {size} B min/median/max = {min(values)}/{statistics.median(values)}/{max(values)}")
    print("Native paired contrasts", differences)
    native = root / "native"
    binary_sha = digest(native / "tma-probe")
    if identities(native / "build.sha256").get("tma-probe") != binary_sha:
        raise ValueError("Native executable differs from its build identity")
    sass = (native / "sass.txt").read_text()
    probe = re.search(r"Function\s*:\s*_Z9tma_probe\S+([^\f]*?)(?=\s+Function\s*:|\Z)", sass, re.S)
    opcodes = set(re.findall(r"/\*[0-9a-f]+\*/\s+(UBLKCP\.S\.G|UTMALDG\.2D)\s", probe[1])) if probe else set()
    if opcodes != {"UTMALDG.2D" if args.tensor_map else "UBLKCP.S.G"}:
        raise ValueError("Native probe SASS does not match the requested TMA addressing mode")
    baseline = root / "sim-8192-1024/gpgpusim.config"
    if digest(baseline) != "24f61b8273942066c6a5a99fb7ea0111b65a196b7a786d05683a338ac2980c51":
        raise ValueError("Starting preset differs from the frozen MatPool configuration")
    base_settings = settings(baseline)
    arms = ("1024", "segment") if args.tensor_map else ("1024", "384", "segment")
    for arm in arms:
        elapsed = []
        for size in SIZES:
            path = root / f"sim-{size}-{arm}"
            log = (path / "sim.log").read_text()
            verify_arm(path, log, binary_sha, base_settings, arm)
            match = re.findall(rf"^PROBE,0,0,{size},(\d+),PASS$", log, re.MULTILINE)
            if len(match) != 1 or counter(log, "gpu_tot_issued_cta") != 1:
                raise ValueError("Missing checksum or launch count")
            wall = float((path / "wall.txt").read_text().split()[0])
            if not 0 < wall < 600:
                raise ValueError("Run exceeds the time budget")
            peak = counter(log, "tma_max_mf_inflight")
            blocked = counter(log, "tma_issue_blocked_inflight_cycles")
            ticks = int(match[0])
            elapsed.append(ticks)
            print(f"{arm} {size} B = {ticks} cycles, peak={peak}, global_cap_blocked={blocked}, wall={wall}s")
        delta = elapsed[2] - elapsed[0]
        print(f"{arm} paired contrast = {delta}, inside native range = {min(differences) <= delta <= max(differences)}")


if __name__ == "__main__":
    main()
