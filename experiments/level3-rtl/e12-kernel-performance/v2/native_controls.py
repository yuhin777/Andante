#!/usr/bin/env python3
"""Validate the Native score placement and enabled-idle CSA controls."""
import argparse
import gzip
import json
from pathlib import Path
import struct
import tarfile

import report
from phases import require


def raw(folder, name, hashes):
    data = gzip.decompress((folder/(name+".gz")).read_bytes())
    require(report.sha256(data) == hashes[name], "raw digest "+name)
    return data


def verify_local(pair, ref, path, arm):
    """Rejoin core-major SMEM samples into the original request and row order."""
    original = ref["raw_sha256"]
    captured = arm["raw_sha256"]
    changed = {"copies0.bin", "copies1.bin", "output.bin"}
    require(all(captured[k] == original[k] for k in original if k not in changed),
            "changed common Native stream")
    scores = []
    for c in (0, 1):
        key = f"copies{c}.bin"
        before = raw(pair/"native", key, original)
        after = raw(path, key, captured)
        # All producer and consumer transfers must survive byte-for-byte,
        # except for one 24 KiB score pass per local row.
        keep, skipped = [], []
        for addr, descriptor in struct.iter_unpack("<II", before):
            if 0x100000 <= addr % (1 << 24) < 0x140000:
                skipped.append((addr, descriptor))
            else:
                keep.append((addr, descriptor))
        require(skipped == [(req*(1 << 24)+0x100000+row*65536, 192)
                            for req in (0, 1) for row in (c, c+2)], "score DMA baseline")
        require(keep == list(struct.iter_unpack("<II", after)), "unexpected TMA difference")
        scores.append(raw(path, f"scores{c}.bin", captured))
    size = 6144*4
    require(all(len(s) == 4*size for s in scores), "SMEM score extent")
    for req in (0, 1):
        rows = []
        for row in range(4):
            start = size*(2*req+row//2)
            rows.append(scores[row%2][start:start+size])
        require(report.sha256(b"".join(rows)) == ref["score_digests"][req], "SMEM score oracle")
        poison = gzip.decompress((path/f"ddr_scores{req}.bin.gz").read_bytes())
        require(poison == bytes([0xa5])*(4*65536), "unexpected DDR scores")
    require(ref["totals"]["strobe_bytes"]-arm["totals"]["strobe_bytes"] == 8*size,
            "changed non-score DDR payload")


def histogram(folder, programs):
    # Count the four consecutive LW instructions of count_four inside
    # the actual linked Top-512 routine. Both the first and refinement
    # passes must agree across requests and with the recorded option.
    loads = struct.pack("<4I", *(0x000ca003 | (32*i << 20) | (rd << 7)
                               for i, rd in enumerate((5, 29, 30, 24))))
    choices = set()
    with tarfile.open(folder/"resident-programs.tgz", "r:gz") as archive:
        for name in ("nativeA", "nativeB"):
            image = archive.extractfile(name+"/code.bin").read()
            require(report.sha256(image) == programs["code_sha256"][name], "Native image digest")
            table = archive.extractfile(name+"/kernel.nm").read().decode().splitlines()
            text = {label: int(pc, 16)-0x80000000 for pc, kind, label in
                    (line.split() for line in table if len(line.split()) == 3) if kind == "T"}
            begin, end = text["csa_topk"], text["csa_producer"]
            require(0 <= begin < end <= 0x4000, "selector bounds")
            count = sum(image[i:i+16] == loads for i in range(begin, end-15, 4))
            require(count in (0, 2), "partial histogram unroll")
            choices.add("unroll4" if count else "scalar")
    require(len(choices) == 1, "inconsistent Native histogram")
    choice = choices.pop()
    options = folder/"controls"
    if options.exists():
        require(options.read_text().strip() == f"CSA_SCORES=smem CSA_HISTOGRAM={choice}",
                "Native control option mismatch")
    return choice


def analyze(pair, folder, idle=None):
    base = report.analyze(pair)
    env = base["environment"]
    history, batches = report.profile(env)
    require(history == 24576 and batches in (2, 4) and env["CSA_SCHEDULE"] == "combined",
            "unsupported Native control profile")
    require((pair/"environment").read_bytes() == (folder/"environment").read_bytes(),
            "different replay environment")
    idle = idle or folder
    old = report.hashes(folder/"original-inputs.sha256")
    require((idle/"environment").read_bytes() == (pair/"environment").read_bytes() and
            report.hashes(idle/"original-inputs.sha256") == old, "different idle profile")
    require(old == base["input_sha256"], "paired input inventory")
    inp = report.hashes(folder/"resident-inputs.sha256")
    require(inp["input.bin"] == old["input.bin"], "different input data")
    programs = report.check_programs(folder, inp, "combined", "resident-programs.tgz")
    require(programs["common_main_sha256"] == base["programs"]["common_main_sha256"],
            "different linked Main")
    changed = {k for k,v in programs["code_sha256"].items() if base["programs"]["code_sha256"][k] != v}
    require(changed == {"nativeA", "nativeB"}, "unexpected program substitution")
    variant = histogram(folder, programs)
    n, m = (base["arms"][mode] for mode in ("native", "mixed"))
    arms = {}
    for mode in ("idle", "resident", "resident_idle"):
        root = idle if mode == "idle" else folder
        path = root/mode
        a = arms[mode] = report.arm(root, mode, history, batches)
        require(a["configuration"] == n["configuration"], "changed setup")
        per_row = 8*batches*(512*2+4) + (4*6144 if mode == "idle" else 0)
        require(all(launch["axi"]["strobe_bytes"] == 4*per_row
                    for launch in a["launches"].values()), "wrong Native layout or head count")
        for c in (0, 1):
            events = a["activity"]["events"][c]
            require(events["cta_release"] == 4, "Native CTA releases")
            require(not events["l2_fold_wr"] and not events["l2_idx_rd"], "Folded L2 transfer")
        for key in ("main_tiles", "commits", "k64_padded_positions", "k64_useful_positions",
                    "k16_positions", "k32_positions", "vector_commands", "vector_lane_launches",
                    "direct_copies", "direct_grants", "d_acks", "preload_bytes"):
            require(a["totals"][key] == n["totals"][key], "changed work "+key)
        if mode == "idle":
            require(a["raw_sha256"] == n["raw_sha256"], "different Native on enabled cluster")
        else:
            extended = dict(n, score_digests=[old[f"scores{i}.bin"] for i in (0, 1)])
            verify_local(pair, extended, path, a)
        for i in (0, 1):
            for name in ("output", "lse"):
                key = f"{name}{i}.bin"
                require(report.sha256(gzip.decompress((path/(key+".gz")).read_bytes())) ==
                        old["expected_"+key], "bad "+key)
    require(arms["resident"]["raw_sha256"] == arms["resident_idle"]["raw_sha256"],
            "different resident Native on enabled cluster")
    times = {k:v["ticks"] for k,v in {**base["arms"], **arms}.items()}
    best = min(("native", "resident"), key=times.get)
    return dict(environment=env, programs=programs, histogram=variant,
                arms=arms, ticks=times, best_native=best,
                native_idle_delta=times["idle"]-times["native"],
                resident_idle_delta=times["resident_idle"]-times["resident"],
                native_cycles_saved=times["native"]-times["resident"],
                best_over_mixed=times[best]/m["ticks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--idle", type=Path, help="reuse matched DDR idle evidence directory")
    args = parser.parse_args()
    print(json.dumps(analyze(args.pair, args.controls, args.idle), indent=2))
