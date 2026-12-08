"""Validate the paired prefix against the frozen native prefix."""
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


root, cap, native = map(Path, sys.argv[1:])
source = Path(__file__).resolve().parents[3] / "e04-validation/rtx5090"
scorer = runpy.run_path(str(source / "rtx5090-joint/score-release-q1.py"))
bf_hash, lse_hash = scorer["REFERENCE_HASHES"][85]
bf = scorer["verified_bytes"](native / "bf16.bin", bf_hash)[:131072]
lse = scorer["verified_bytes"](native / "lse.bin", lse_hash)[:512]
require((cap / "out.bin").read_bytes()[:131072] == bf, "frozen native BF16 control")
ref_lse = scorer["decode_lse"](lse, 128)
require(hashlib.sha256((cap / "manifest.json").read_bytes()).hexdigest() ==
        "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc", "manifest")
results = dict(reference_bf16=bf_hash, reference_lse=lse_hash)
path = root / "two-row"
log = (path / "simulation.log").read_text()
require((path / "simulation.exit").read_text().strip() == "0", "exit code")
data = (path / "paired-out.bin").read_bytes()
different, outside, maxabs, rel = scorer["bf16_stats"](data, bf, 65536)
values = scorer["decode_lse"]((path / "paired-lse.bin").read_bytes(), 128)
maxlse = max(abs(x-y) for x,y in zip(values, ref_lse))
record = dict(bf16_elements=65536, bf16_unequal=different, bf16_outside=outside, bf16_max_abs=maxabs,
              bf16_relative_rms=rel, lse_heads=128, lse_max_abs=maxlse)
record["numerics_pass"] = outside == 0 and rel < 0.05 and maxlse <= 1e-5
require(json.loads((root / "paired.json").read_text())["peer_feedback"] is False, "feedback")
require((path / "paired-status.bin").read_bytes() == bytes(8), "both CTA statuses")
ids = (path / "paired-ids.bin").read_bytes()
actual = (path / "paired-mapped.bin").read_bytes()
local = (cap / "local.bin").read_bytes()
extra = (cap / "extra.bin").read_bytes()
expected = b"".join(local[r*512:(r+1)*512] + extra[r*2048:(r+1)*2048] for r in range(2))
require(ids == (cap / "ids.bin").read_bytes()[:4096], "all 1024 selected IDs")
require(actual == expected, "all 1280 translated slots")


def fields(s):
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", s)}


scans = [fields(line) for line in log.splitlines() if line.startswith("Andante scan wave=")]
waves = [fields(line) for line in log.splitlines() if line.startswith("Andante wave=")]
require(len(scans) == 2 and {s["ordinal"] for s in scans} == {0, 1} and
        all(not s["aborted"] and s["peer_reports"] == 0 and s["key_bytes"] > 0 and
            s["store_bytes"] == 2048 for s in scans), "two independent scans")
require(len(waves) == 2 and all(w["failed"] == 0 and w["reports"] == 2 for w in waves)
        and waves[0]["cycle"] < waves[1]["cycle"], "consumer drain")
require("PASS Andante paired pilot" in log, "launcher verdict")
record.update(exact_ids=1024, exact_slots=1280, scans=scans, waves=waves,
              total_cycles=int(re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M)[-1]))
require(record["numerics_pass"], "numerical gates")
results["pilot"] = record
print(json.dumps(results, indent=2, allow_nan=False))
