"""Extract elapsed core cycles from a joined CSA prefix and the two E4 attention probes."""

import hashlib
import json
import math
from pathlib import Path
import re


PROFILE = {
    "gpgpusim.config": "6d2b031155b12c126417f3cc0fe097a320da2661a7f3e55b778e10ee9914e5e8",
    "config_ampere_islip.icnt": "3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c",
    "sass_primary_hints.rules": "cdb5a764dd0c5b2ef407dfbfd49bf5d6d391f760f23070a9c9efb766895f5549",
}
CLOCKS = "2895:2895:2317:13801"
CAPTURE = "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc"
HOLDOUT = "4b39e7d8cf1c331ca2833d66dc346a35784eeb48e3c1783079791615bbd71c5e"
ATTENTION = ("_Z33sparse_mla_prefill_mg_dual_kernelIL9ModelType1EL13QkComputeMode1ELi64ELi0ELi0ELi2EEv"
             "PK13__nv_bfloat16PKhPKiS6_S8_PS2_PfPKf17PrefillColdParams")
INDEX = "_ZN10flashinfer17sm120_dsa_indexer"
SCORE = INDEX + "12score_kernelILi64ELNS0_4ModeE3ELb1ELi{}EEEvNS0_11ScoreParamsE14CUtensorMap_stS4_S4_S4_S4_"
K64 = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"


def _require(ok, field):
    if not ok:
        raise ValueError(f"Invalid CSA evidence for {field}")


def _hashes(path):
    hashes = {}
    for line in path.read_text().splitlines():
        digest, file = line.split(maxsplit=1)
        name = re.sub(r"^(libcudart\.so)(?:\.\d+)+$", r"\1", Path(file).name)
        _require(re.fullmatch("[a-f0-9]{64}", digest) and name not in hashes, path)
        hashes[name] = digest
    return hashes


def _read(run):
    _require((run / "simulation.exit").read_text().strip() == "0", run)
    log = (run / "simulation.log").read_text()
    identity = _hashes(run / "identity.sha256")
    for name, expected in PROFILE.items():
        _require(hashlib.sha256((run / name).read_bytes()).hexdigest() == identity.get(name) == expected,
                 run / name)
    _require(re.findall(r"^-gpgpu_clock_domains[ \t]+(\S+)", log, re.M) == [CLOCKS], "clock domains")
    _require("libcudart.so" in identity, "simulator library")
    return log, identity


def _intervals(log, grids):
    launches = re.findall(r"pushing kernel '([^']+)' to stream 0, gridDim= \((\d+),1,1\) "
                          r"blockDim = \((\d+),1,1\)", log)
    _require([(name, int(n), int(t)) for name, n, t in launches] == grids, "launch signatures")
    records = re.findall(r"^observed_kernel_uid=(.*)$", log, re.M)
    _require(len(records) == len(grids), "kernel count")
    edges = []
    for uid, record in enumerate(records, 1):
        match = re.fullmatch(rf"{uid} first_issue=(\d+) retired=(\d+)", record)
        _require(match, f"kernel {uid}")
        first, retired = map(int, match.groups())
        _require((not edges or edges[-1][1] <= first) and first < retired, "serial intervals")
        edges.append((first, retired))
    cycles = re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M)
    issued = re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M)
    completed = re.findall(r"^ctas_completed (\d+),", log, re.M)
    _require(cycles and int(cycles[-1]) >= edges[-1][1] and issued and completed
             and int(issued[-1]) == int(completed[-1]) == sum(n for _, n, _ in grids), "final counters")
    return edges


def _attention(log, label, rows):
    elements = rows * 64 * 512
    (stats,) = re.findall(r"^.* BF16 elements=.*$", log, re.M)
    match = re.fullmatch(rf"{label} BF16 elements={elements} unequal_bits=(\d+) max_abs=(\S+) "
                         r"relative_rms=(\S+) outside_tolerance=0", stats)
    _require(match and int(match[1]) <= elements and 0 <= float(match[2]) < math.inf
             and 0 <= float(match[3]) < 0.05, "BF16 validation")


def _wave(run, rows):
    log, identity = _read(run)
    _require(identity.get("manifest.json") == HOLDOUT and "attention_sim" in identity
             and any(name.endswith("observer.so") for name in identity), "attention probe identity")
    ((first, retired),) = _intervals(log, [(ATTENTION, 2 * rows, 384)])
    _attention(log, f"First {rows} queries", rows)
    _require(f"PASS all 64 heads of each of the first {rows} queries" in log.splitlines(), "heads")
    return retired - first, identity


def anchors(joined: Path, q84: Path, q86: Path) -> dict:
    """Check launcher verdicts and identities. Use score-release-q1.py for raw BF16/LSE checks."""
    first_wave, identity = _wave(q84, 84)
    both, second = _wave(q86, 86)
    _require(identity == second and both > first_wave, "matched attention waves")
    log, ids = _read(joined)
    images = _hashes(joined / "images.sha256")
    runtime = _hashes(joined / "runtime.sha256")
    capture = json.loads((joined / "capture.json").read_text())
    _require(ids["libcudart.so"] == identity["libcudart.so"] == runtime.get("libcudart.so")
             and all(name in ids and ids[name] == images.get(name) for name in ("replay", "observe.so"))
             and capture.get("seed") == 713 and capture.get("verified_files") == 25
             and capture.get("manifest_sha256") == ids.get("manifest.json") == CAPTURE, "joined replay identity")

    ((rows, masks),) = re.findall(r"^PASS (\d+) causal row bounds and (\d+) resident class masks$", log, re.M)
    rows, masks = int(rows), int(masks)
    _require(0 < rows <= 1024 and rows % 2 == 0 and masks == (rows + 255) // 256, "resident prefix")
    blocks = min(rows // 2, 170)
    edges = _intervals(log, [(INDEX + "11rows_kernelENS0_10RowsParamsE", masks, 256),
                             (SCORE.format(4), blocks, 384), (SCORE.format(2), blocks, 384),
                             ("count_ids", rows, 128), ("map_batch", rows, 128), (ATTENTION, 2 * rows, 384)])
    for name, width in (("ids", 512), ("counts", 1), ("lens", 1), ("local", 128),
                        ("extra", 512), ("out", 64 * 512)):
        _require(re.search(rf"^PASS .*/{name}\.bin \({rows * width} elements\)$", log, re.M), name)
    _attention(log, "Attention", rows)

    # Several warps can enter K64 arithmetic on the same earliest cycle.
    starts = []
    for line in re.findall(r"FIRST_QK [^\n]*", log):
        match = re.fullmatch(r"FIRST_QK cycle=(\d+) kernel=3 sm=(\d+) cta=(\d+) warp_in_cta=(\d+) "
                             r"lane_mask=0x([0-9a-f]+) pc=0x[0-9a-f]+ instruction_uid=\d+ opcode="
                             + re.escape(K64), line)
        _require(match and edges[2][0] <= int(match[1]) < edges[2][1]
                 and int(match[2]) < 170 and int(match[3]) < blocks and int(match[4]) < 384 // 32
                 and 0 < int(match[5], 16) < 2**32, "K64 start")
        starts.append(int(match[1]))
    _require(starts, "missing K64 start")
    (output,) = re.findall(r"^FINAL_OUTPUT (.*)$", log, re.M)
    ack = re.fullmatch(rf"bytes={rows * 64 * 512 * 2} cycle=(\d+)", output)
    _require(ack and edges[5][0] <= int(ack[1]) <= edges[5][1], "final BF16 acknowledgment")
    return dict(first_wave=first_wave, next_wave=both - first_wave,
                qk_offset=min(starts) - edges[2][0], ack_tail=edges[5][1] - int(ack[1]))
