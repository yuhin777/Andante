"""Extract the board and link inputs used by the SRAM-CIM scheduler."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def require(ok, context):
    if not ok:
        raise ValueError(f"Invalid prefill input {context}")


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, value)
    return value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA256 for {path}")
    return json.loads(data)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def board(folder):
    freeze = json.loads((folder / "freeze.json").read_text())
    profile = verified(folder / "profile-rtx5090.json", freeze["profile_file_sha256"])
    run_id = freeze["run_id"]
    require(run_id not in ("", ".", "..") and Path(run_id).name == run_id, "probe run ID")
    probe = folder.parent / run_id / "summary.json"
    raw = verified(probe, freeze["probe_summary_sha256"])
    residuals = folder / "memory_calibration_residuals.csv"
    speeds = {}
    for label, size in (("l2_gbps", 16), ("dram_gbps", 512)):
        key = f"read_cg_mib{size}_c170_w16"
        row, = (r for r in rows(residuals) if r["config_id"] == key)
        ref, = (r for r in raw["entries"] if r["config_id"] == key)
        for r in (row, ref):
            require(r["role"] == "calibration" and r["unit"] == "GB/s", key)
        speeds[label] = positive(float(row["measured"]))
        require(speeds[label] == ref["median"], key)

    def value(key):
        return positive(profile[key]["value"])

    l2 = value("rop_cycles") + value("return_cycles")
    params = dict(sms=value("sms"), mhz=float(value("core_mhz")),
                  launch=value("cta_launch_cycles"), grid_launch=value("grid_launch_cycles"),
                  credits=value("sm_queue_sectors"),
                  l2_cycles=l2, dram_cycles=round(l2 + value("dram_latency_q16") / 65536), **speeds)
    files = (folder / "freeze.json", folder / "profile-rtx5090.json", residuals, probe)
    return params, {str(p.relative_to(folder.parent)): sha(p) for p in files}


def write(path, doc):
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="Frozen E4 run with freeze.json")
    parser.add_argument("--out", type=Path, required=True, help="New calibration.json path")
    args = parser.parse_args()
    params, sources = board(args.calibration.resolve())
    write(args.out, dict(board=params, sources=sources))
