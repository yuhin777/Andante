"""Offline instruction evidence for the CSA calibration and validation procedure."""

import json
import subprocess
import sys

from replay import HERE, digest
from software import e4
from model.hybrid.workloads.csa.architecture import require


def check_profile(cfg, profile):
    """Bind the calibration probes to the physical profile used for this study."""
    fields = {}
    for line in profile.splitlines():
        parts = line.split("#")[0].split()
        if len(parts) >= 2:
            fields[parts[0]] = parts[1]
    clocks = [cfg["mhz"][d] for d in ("core", "interconnect", "l2", "dram")]
    l2, mem = cfg["l2"], cfg["dram"]
    require(cfg["profile"] == "sparse-5090" and cfg["sm"] == 120 and
            cfg["sms"] == int(fields["-gpgpu_n_clusters"]) == 170 and
            clocks == [2895, 2895, 2317, 13801] and
            fields["-gpgpu_clock_domains"] == ":".join(map(str, clocks)), "SM120 clock or SM mismatch")
    require(int(fields["-gpgpu_n_mem"]) == mem["channels"] == 16 and
            mem["bytes_per_burst"] == 32 and mem["ticks_per_burst"] == 4 and
            l2["partitions"] == 16 * int(fields["-gpgpu_n_sub_partition_per_mchannel"]) == 128 and
            l2["sector_bytes"] == 32 and
            (l2["sets"], l2["ways"], l2["line_bytes"], l2["mshrs"], l2["merge_limit"])
            == (256, 24, 128, 192, 96) and
            fields["-gpgpu_cache:dl2"] == "S:256:128:24,L:B:m:L:P,A:192:96,32:0,32" and
            fields["-gpgpu_l2_rop_latency"] == "260" and fields["-dram_latency"] == "254",
            "Memory profile differs from the trace backend")


def fit(root):
    """Refit only Q2048 and retain the checked simulator anchors from E4."""
    card = e4.read(root / "calibration.json")
    base = e4.rates(root / "matrix")
    sources = dict(base.pop("sources"))
    if any(card[k] != v for k, v in base.items()):
        raise ValueError("E4 rate card disagrees with the Q2048 refit")
    evidence = root / "evidence"
    probes = dict(joined=evidence / "joined-complete", q84=evidence / "fixed-642807-q84",
                  q86=evidence / "fixed-642807-q86")
    if e4.anchors(**probes) != card["anchors"]:
        raise ValueError("E4 anchors disagree with the replay logs")
    for prefix, folder in probes.items():
        for name in ("simulation.log", "identity.sha256"):
            sources[f"{prefix}/{name}"] = digest(folder / name)
    if sources != card["sources"]:
        raise ValueError("Unexpected E4 calibration sources")
    return card


def validate(root, cfg, fresh=None, holdout=None):
    """Verify original calibration logs and optional independent instruction reruns."""
    check_profile(cfg, (root / "evidence/joined-complete/gpgpusim.config").read_text())
    card = fit(root)
    evidence = dict(archived_anchors=card["anchors"])
    if fresh:
        if (fresh / "paired").is_dir():
            script = HERE / "paired/check.py"
            checked = subprocess.check_output([sys.executable, "-B", script, fresh / "paired",
                                               fresh / "inputs/seed-713", fresh / "ref85"])
            evidence["paired"] = json.loads(checked)["pilot"]
        probes = (fresh / "joined", fresh / "waves/q84", fresh / "waves/q86")
        require(all(digest(d / "gpgpusim.config") == digest(root / "evidence/joined-complete/gpgpusim.config")
                    for d in probes), "Conflicting FlashGPU-Sim hardware profiles")
        anchors = e4.validated_anchors(*probes, holdout)
        require(anchors == card["anchors"], "Unified replay changed the instruction anchors")
        evidence.update(unified_anchors=anchors, logs={str(d): digest(d / "simulation.log") for d in probes})
    return card, evidence
