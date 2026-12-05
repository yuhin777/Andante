"""Compare the E5 Decode launch 5 holdout to the paper simulator, without rounding."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import re

from kernel_interval import observed_interval

SYMBOL = "_llama3_layer_rmsnorm_tile"
ENTRY = SYMBOL + "_launch5"
MARK = "Validation PASSED for arg[2]: all 1048576 elements match"


def only(items, label):
    if len(items) != 1:
        raise ValueError(f"Expected exactly one {label}, found {len(items)}")
    return items[0]


def read_run(path, archive_hashes, runtime_hash, config_hash, hints_hash, *, activity=None):
    with gzip.open(path / "simulation.log.gz", "rt", errors="replace") as log:
        output = log.read()
    if output.count(MARK) != 1 or "Validation FAILED" in output:
        raise ValueError(f"{path}: full FP16 output validation failed")
    for pattern, expected in [
        (r"^kernel_name = (\S+)\s*$", SYMBOL),
        (r"^gpu_tot_issued_cta = (\d+)\s*$", "256"),
    ]:
        if only(re.findall(pattern, output, re.MULTILINE), pattern) != expected:
            raise ValueError(f"{path}: wrong kernel name or launch size")
    total = int(only(re.findall(r"^gpu_tot_sim_cycle = (\d+)\s*$", output, re.MULTILINE), "cycle count"))
    wall = Decimal((path / "wall.txt").read_text().strip())
    if total <= 0 or not (0 < wall < 600):
        raise ValueError(f"{path}: invalid cycle count or wall time")
    hashes = {}
    for line in (path / "identity.sha256").read_text().splitlines():
        value, name = line.split(maxsplit=1)
        key = Path(name).name
        if key in hashes:
            raise ValueError(f"{path}: duplicate identity for {key}")
        hashes[key] = value
    for name, value in archive_hashes.items():
        if hashes.get(name) != value:
            raise ValueError(f"{path}: different capture bytes for {name}")
    config = (path / "gpgpusim.config").read_bytes()
    if re.findall(rb"^-gpgpu_clock_domains[ \t]+(\S+)", config, re.MULTILINE) != [b"1800:1800:1800:14001"]:
        raise ValueError(f"{path}: incorrect E5 clock override")
    preset = {
        "gpgpusim.config": config_hash,
        "config_ampere_islip.icnt": "3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c",
        "sass_primary_hints.rules": hints_hash,
    }
    for name, frozen_hash in preset.items():
        if hashes.get(name) != frozen_hash or hashlib.sha256((path / name).read_bytes()).hexdigest() != frozen_hash:
            raise ValueError(f"{path}: {name} differs from the frozen preset")
    if hashes["libcudart.so.12"] != runtime_hash:
        raise ValueError(f"{path}: runtime differs from frozen SHA-256")
    if activity is not None:
        activity.update(observed_interval(output, total))
    return total, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Archive, manifest, historical and candidate directories")
    parser.add_argument("candidate_runtime_sha256")
    parser.add_argument("candidate_e5_config_sha256", help="Frozen preset with the official E5 clock override applied")
    parser.add_argument("--candidate-profile", choices=("integrated", "release"), default="integrated",
                        help="Select the frozen opcode guide; release also verifies the observed interval")
    args = parser.parse_args()
    root = args.evidence
    manifest_data = (root / "archive-manifest.json").read_bytes()
    if hashlib.sha256(manifest_data).hexdigest() != "c7eb720f2b318ec79cf245e13414168f5028d47c8fd7c7a628076a9e8de06766":
        raise ValueError("Archive manifest differs from the preselected capture")
    manifest = json.loads(manifest_data)
    archive = {}
    for item in manifest:
        file = root / "archive" / item["member"]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{file}: archive digest mismatch")
        archive[item["member"]] = digest
    replay_files = [ENTRY, *(f"{ENTRY}_kernel.{ext}" for ext in ("fatbin", "ptx", "cubin")),
                    *(f"{ENTRY}_arg{suffix}.bin" for suffix in ("0", "1", "2", "2_output"))]
    inputs = {name: only([digest for member, digest in archive.items() if Path(member).name == name], name)
              for name in replay_files}
    summary = root / "archive" / only([m for m in archive if m.endswith("/ncu-rep/decode/summary.csv")], "NCU summary")
    with summary.open() as source:
        row = only([r for r in csv.DictReader(source) if r["kernel"] == SYMBOL and r["launch_id"] == "5"], "reference row")
    reference = Decimal(row["sm_cycles"])
    historical, hist_wall = read_run(
        root / "historical", inputs,
        "68514fbe13f1136b8a8a24da91900a0bcc6bcfe310eca6cdc895048167f07d86",
        "4af81b39fbec6b80023a1be57b4be0c7b451285e93fc4d749d63ab90c73b83a0",
        "cdb5a764dd0c5b2ef407dfbfd49bf5d6d391f760f23070a9c9efb766895f5549",
    )
    release = args.candidate_profile == "release"
    activity = {} if release else None
    candidate, cand_wall = read_run(
        root / "candidate", inputs, args.candidate_runtime_sha256, args.candidate_e5_config_sha256,
        ("cdb5a764dd0c5b2ef407dfbfd49bf5d6d391f760f23070a9c9efb766895f5549" if release else
         "bda6987e02e24341de168d71be45e123f43ca5067b38af0cba770431b00d77a0"),
        activity=activity,
    )
    historical_error = abs(historical - reference)
    candidate_error = abs(candidate - reference)
    passed = candidate_error <= historical_error
    print(json.dumps({
        "hardware_sm_cycles": str(reference),
        "historical_process_cycles": historical, "candidate_process_cycles": candidate,
        "historical_absolute_error_cycles": str(historical_error),
        "candidate_absolute_error_cycles": str(candidate_error),
        "historical_absolute_error_pct": str(100 * historical_error / reference),
        "candidate_absolute_error_pct": str(100 * candidate_error / reference),
        "historical_wall_seconds": str(hist_wall), "candidate_wall_seconds": str(cand_wall),
        "no_worse_than_artifact": passed,
        **({"candidate_activity": activity} if release else {}),
    }, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
