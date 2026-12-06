#!/usr/bin/env python3
"""Rebuild the RTX 5090 CSA references from raw captures. Requires Python 3.11+.

Run audit.py MATRIX EXPERIMENTS > audit.json. MATRIX is the extracted prefill-matrix
directory with e1, e2, profiles/*.sqlite.gz and the published CSVs. EXPERIMENTS
is the local results tree, including the E3 pipeline, E4 prefix and E5 shipping
producer controls. Use --repo to check archived driver hashes in Git history.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sqlite3
import struct
import subprocess
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import median

FLASHINFER = "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
DRIVERS = "332692984f3eea84861070ea41491f85cc3abbb4"
HASH_FIELDS = ("ids_sha256", "slots_sha256", "output_sha256")
STAGES = ("prepare", "index", "count_and_map", "attention", "index_to_output")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check(value, reference, name):
    require(math.isclose(value, float(reference), abs_tol=1e-8), f"{name}: {value} != {reference}")


def csv_index(path, *keys):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    table = {tuple(row[k] for k in keys): row for row in rows}
    require(len(table) == len(rows), f"duplicate keys in {path}")
    return table


def kernels(path):
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(gzip.decompress(path.read_bytes()))
        return db.execute("""
            SELECT (k.graphNodeId >> 32), k.start, k.end, s.value,
                   k.staticSharedMemory + k.dynamicSharedMemory
              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
             ORDER BY k.start
        """).fetchall()


def union_us(intervals):
    end = total = 0
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total / 1000


def traces(raw, shape, overlap):
    launches = kernels(raw / "profiles" / f"e1-{shape}.sqlite.gz")
    names = [row[3] for row in launches]
    index = [n for n in names if "sm120_dsa_indexer" in n]
    require(index and names[-3:-1] == ["count_ids", "map_batch"]
            and "sparse_mla_prefill_mg_dual_kernel" in names[-1]
            and names[-3-len(index):-3] == index and names.count("pack_index") == 2
            and names.count("append_cache") == 2, f"{shape}: unexpected E1 sequence")
    graphs = {}
    for graph, start, end, name, shared in kernels(raw / "profiles" / f"e2-{shape}.sqlite.gz"):
        graphs.setdefault(graph, []).append((start, end, name, shared))
    result = {}
    for mode, graph in zip(("AB", "BA"), graphs.values(), strict=True):
        a = [k for k in graph if "sm120_dsa_indexer" in k[2]]
        b = [k for k in graph if "sparse_mla" in k[2]]
        require([k[2] for k in a] == index and [k[2] for k in b] == names[-1:],
                f"{shape}/{mode}: kernel identity")
        intervals = [(max(x, u), min(y, v), m+n) for x, y, _, m in a for u, v, _, n in b
                     if max(x, u) < min(y, v)]
        row = dict(index_kernels=len(a), attention_kernels=len(b),
                   device_overlap_us=union_us((x, y) for x, y, _ in intervals),
                   forced_cross_sm_overlap_us=union_us((x, y) for x, y, size in intervals
                                                       if size > 102400))
        for k, v in row.items():
            check(v, overlap[shape, mode][k], f"{shape}/{mode}/{k}")
        result[mode] = row
    return result


def contention(e2):
    """Wall time uses last completion. Slowdown uses the branch's own event span."""
    result = {}
    for mode in ("A", "B", "AB", "BA"):
        samples = e2["samples"][mode]
        require(len(samples) == 25, f"{mode}: expected 25 samples")
        for sample in samples:
            for k in ("completion_us", "active_us"):
                require(set(sample[k]) == set(mode) and all(
                    math.isfinite(t) and t > 0 for t in sample[k].values()), f"{mode}: invalid {k}")
        last = median(max(s["completion_us"].values()) for s in samples)
        check(last, e2["last_completion_median_us"][mode], mode)
        result[f"{mode}_last_us"] = last
        for b in mode:
            result[f"{mode}_{b}_span_us"] = median(s["active_us"][b] for s in samples)
    for mode in ("AB", "BA"):
        total = result["A_last_us"] + result["B_last_us"]
        result[f"{mode}_saved_pct"] = 100 * (1 - result[f"{mode}_last_us"] / total)
        for b in mode:
            result[f"{mode}_{b}_slowdown"] = result[f"{mode}_{b}_span_us"] / result[f"{b}_{b}_span_us"]
    return result


def timing(data, key, queries):
    stage = data[key]
    samples = stage["samples_us"]
    require(len(samples) == 21 and all(math.isfinite(x) and x > 0 for x in samples), key)
    check(median(samples), stage["median_us"], key)
    return median(samples) / queries


def grouped(path, fixture, hashes):
    point = read(path)
    modes = ["whole", "serial128", "overlap128", "serial512", "overlap512"]
    require(point["expected_sha256"] == hashes and point["fixture_sha256"] == fixture
            and set(point["checked_modes"]) == set(modes) and len(point["rounds"]) == 21
            and point["environment"]["flashinfer_revision"] == FLASHINFER, str(path))
    return {mode: median(r[mode]["full_us"] for r in point["rounds"]) for mode in modes}


def hardware(raw, experiments):
    summary = csv_index(raw / "summary.csv", "shape")
    overlap = csv_index(raw / "overlap.csv", "shape", "order")
    require(len(summary) == 24 and len(overlap) == 48, "incomplete capture set")
    fixtures, results = {}, {}
    sources = None
    for batch, ctx, chunk in product((1, 32), (32, 64, 128, 256, 512, 1024), (1024, 2048)):
        shape = f"b{batch}-h{ctx}k-q{chunk}"
        row = summary[shape,]
        e1, e2 = (read(raw / d / f"{shape}.json") for d in ("e1", "e2"))
        queries = batch * chunk
        env, fixture = e1["environment"], e1["fixture_sha256"]
        if sources is None:
            sources = env["verified_sources"]
        require((e1["status"], e1["seed"], e1["length"], e1["batch"], e1["rows_per_request"])
                == ("ok", 713, ctx * 1024, batch, chunk) and env["gpu"] == "NVIDIA GeForce RTX 5090"
                and env["sms"] == 170 and env["flashinfer_revision"] == FLASHINFER
                and env["verified_sources"] == sources and len(sources) == 4, shape)
        require(fixture == fixtures.setdefault((ctx, chunk), fixture) == e2["fixture_sha256"],
                f"{shape}: fixture mismatch")
        correct = e1["correctness"]
        hashes = {k: [r[k] for r in correct] for k in HASH_FIELDS}
        require(len(correct) == batch and len(set(hashes["ids_sha256"])) == batch
                and hashes == e1["marked"]["replay_hashes"] == e1["uninstrumented"]["replay_hashes"],
                f"{shape}: replay mismatch")
        for record in correct:
            a = record["attention"]
            require(record["rows"] == chunk and a["elements"] == chunk * 64 * 512
                    and 0 <= a["relative_rms"] < 0.05 and a["fp8_weight_bound_violations"] == 0
                    and 0 <= a["archive_tolerance_misses"] <= a["elements"] * 1e-4, f"{shape}: oracle")
        stages = {k: timing(e1["marked"], k, queries) for k in STAGES}
        for k in STAGES[:4]:
            check(stages[k], row[f"{k}_us_per_query"], f"{shape}/{k}")
        c = timing(e1["uninstrumented"], "complete", queries)
        check(c * queries / 1000, row["full_ms"], shape)
        i, a = stages["index"], stages["attention"]
        # Preserve the uninstrumented C median. Separate marked medians need not add to it.
        p = c - i - a
        ideal = p + max(i, a)
        e2_summary = contention(e2)
        for k, v in e2_summary.items():
            check(v, row[k], f"{shape}/{k}")
        results[shape] = dict(
            fixture_sha256=fixture, replay_hashes=hashes, queries=queries,
            marked_us_per_query=stages, full_batch_us=c * queries, C_us_per_query=c,
            residual_us_per_query=p, ideal_us_per_query=ideal,
            stage_speedup=(i + a) / max(i, a), ideal_speedup=c / ideal,
            R90_us_per_query=c - .9 * (c - ideal), e2=e2_summary,
            traces=traces(raw, shape, overlap),
            marked_sm_mhz_range=[min(e1["marked"]["sm_mhz_after_sample"]),
                                 max(e1["marked"]["sm_mhz_after_sample"])],
            substitutions_vs_fp64=sum(r["index_arithmetic"]["winner_substitutions_vs_fp64"]
                                       for r in correct))
        if chunk == 1024 and ctx in (128, 512):
            path = experiments / "level1-rtx5090/e3-pipeline/results/20261204-pr25-39ce381/data"
            results[shape]["grouped_full_us"] = grouped(path / f"{shape}.json", fixture, hashes)
    return {"flashinfer_revision": FLASHINFER, "verified_sources": sources, "shapes": results}


def calibration(experiments):
    root = experiments / "level2-sm120/e04-validation/results/pr26-progress-20261205"
    evidence = read(root / "unified-score/table-evidence.json")
    prefixes, waves = {}, {}
    for seed, sizes in ((713, (1, 85, 86)), (92741, (84, 86)), (384619, (83, 86)), (642807, (84, 86))):
        for size in sizes:
            name = f"{seed}/{size}"
            r = evidence[name]
            cycles = r["retired"] - r["first_issue"]
            require(r["numerics_pass"] and r["launcher_pass"] and r["retired"] + r["drain_cycles"] == r["total_cycles"]
                    and r["ctas"] == 2 * size and r["bf16_elements"] == size * 64 * 512
                    and r["lse_elements"] == size * 64 and r["bf16_outside_tolerance"] == 0
                    and r["clock_domains_mhz"] == "2895:2895:2317:13801"
                    and cycles == r["active_cycles"], name)
            error = 100 * (cycles / 2895 / r["hardware_us"] - 1)
            check(abs(error), r["abs_error_pct"], name)
            prefixes[name] = dict(hardware_us=r["hardware_us"], active_cycles=cycles,
                                  simulator_us=cycles / 2895, error_pct=error)
        lo, hi = (prefixes[f"{seed}/{size}"] for size in sizes[-2:])
        waves[seed] = 100 * ((hi["active_cycles"] / lo["active_cycles"]) /
                             (hi["hardware_us"] / lo["hardware_us"]) - 1)
    probes = {}
    for (case,), row in csv_index(root / "unified-score/independent/summary.csv", "case").items():
        error = 100 * (float(row["simulated"]) / float(row["native"]) - 1)
        check(error, row["signed_error_percent"], case)
        probes[case] = error
    stock = experiments / "level2-sm120/e05-operator/results/20261205-stock-b-async/upstream-native/sim"
    failures = {}
    for case, count in (("v4", 1), ("v4-4", 4)):
        ref, native, sim = (struct.unpack(f"<{512 * count}i", (stock / case / path).read_bytes())
                            for path in ("inputs/ids.bin", "native/observed-ids.bin", "observed-ids.bin"))
        require(ref == native, case)
        overlaps = [len(set(ref[i:i+512]) & set(sim[i:i+512])) for i in range(0, len(ref), 512)]
        require(overlaps == read(stock / "correctness.json")[case]["per_row_overlap"], case)
        failures[case] = dict(simulator_exact=sim == ref, members_per_row=overlaps)
    return dict(attention_prefix=prefixes, wave_ratio_error_pct=waves,
                probe_error_pct=probes, shipping_producer=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args()
    output = hardware(args.matrix, args.experiments)
    output["calibration"] = calibration(args.experiments)
    if args.repo:
        checks = {}
        for line in (args.matrix / "drivers.sha256").read_text().splitlines():
            expected, name = line.split()
            blob = subprocess.check_output(["git", "-C", args.repo, "show",
                                            f"{DRIVERS}:experiments/level1-rtx5090/{name}"])
            if name == "e01-full-batch/reference.py":
                for source, digest in output["verified_sources"].items():
                    require(source.encode() in blob and digest.encode() in blob, source)
            checks[name] = hashlib.sha256(blob).hexdigest() == expected
            require(checks[name] or name == "trace_matrix.py", name)
        output["driver_hash_matches"] = checks
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
