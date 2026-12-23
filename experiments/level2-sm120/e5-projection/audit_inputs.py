"""Bind the V7 layout, launch and address probes to frozen Native records."""

import csv
import json
from math import isfinite
from statistics import median

from sweep import KEYS, check, close, require, write
from confirmed import digest

SCAN_SHA = "e4f1a8d6a31ada8bf18bc7e412597e0bd59bbfe9a820728c7ea5682c0ec790df"
OLD_SHA = "5a5703890344da83f4f808b0570a6640cafdb138dcc669f89ba14b54686c4835"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def controls(paths):
    """Interleaved CUDA-event chain and submission-only medians at each B."""
    expected = {(b, i, a) for b in range(1, 17) for i in range(101) for a in ("chain", "submit")}
    require(len(set(path.resolve() for path in paths)) == 3, "Need three separate control files")
    rounds = []
    for path in paths:
        rows = read(path)
        run = {(int(r["batch"]), int(r["pair"]), r["arm"]): r for r in rows}
        require(set(run) == expected and len(rows) == len(run), f"Bad control roster {path}")
        require(all(isfinite(float(r[k])) and float(r[k]) > 0 for r in rows
                    for k in ("device_us", "host_submit_us", "host_complete_us")), "Invalid controls")
        require(all(float(r["host_complete_us"]) >= float(r["host_submit_us"]) for r in rows),
                "Negative host wait")
        rounds.append(run)
    require(len(rounds) == 3, "Need all three independent repetitions")
    for b in range(1, 17):
        def values(field, arm="chain"):
            return [float(run[b, i, arm][field]) for run in rounds for i in range(101)]

        times = sorted(values("device_us"))
        yield dict(batch=b, chain_us=median(times), submit_us=median(values("device_us", "submit")),
                   chain_p05_us=times[15], chain_p95_us=times[-16], rounds=len(times),
                   host_submit_us=median(values("host_submit_us")), host_complete_us=median(values("host_complete_us")))


def layout(file, ref, manifest):
    raw = json.loads(file.read_bytes())
    request, expected = raw["request"], ref["requests"][0]
    require(raw["tier"] == "confirm" and raw["schema"] == "sm120.direct-preparation.v1"
            and raw["manifest_sha256"] == manifest and raw["batch"] == 1 and raw["verified"] is True
            and raw["seed_offset"] == ref["seed_offset"] and raw["device"]["uuid"] == ref["device"]["uuid"]
            and all(request[k] == expected[k] for k in ("seed", "inputs_sha256", "hidden_sha256",
                                                       "weights_sha256", "ids_sha256", "maps_sha256", "output_sha256",
                                                       "lse_sha256", "results_sha256")),
            f"Unpaired direct profile {file}")
    x = raw["layout"]
    require(x["workload"] == ref["workload"] and x["context"] == ref["context"] and x["rows"] == 1024
            and x["direct_repack_bytes"] == x["direct_readback_bytes"] == 0
            and all(x[k] == ref["conversion"][k] for k in ("query_bytes", "append_bytes")),
            "Incorrect destination layout")
    heads, width, kv, compression = {
        "csa": (64, 512, 584, 4), "glm": (64, 512, 528, 4), "ernie": (64, 576, 1152, 1),
        "kimi": (96, 576, 1152, 1), "mistral": (64, 576, 656, 1), "ax": (64, 576, 656, 1),
        "dots_bf": (128, 576, 1152, 1)}[ref["workload"]]
    require(x["main_query_bytes"] == 1024 * heads * width * 2
            and x["kv_append_bytes"] == kv * (1280 if ref["workload"] == "csa" else 1024)
            and x["history_bytes"] == 68 * ((x["context"] - 1024) // compression),
            "Mismatched Main or history footprint")
    t = raw["timing"]
    require(set(t["median_us"]) == {"native", "adapted", "matched_split", "direct", "adapter",
                                   "native_main", "direct_main"} and len(t["paired_delta_us"]) == 5,
            "Wrong direct preparation probes")
    samples = t["samples_us"]
    require(len(samples) == 21 and all(set(s) == set(t["median_us"]) and all(
        isfinite(v) and v > 0 for v in s.values()) for s in samples), "Invalid preparation probes")
    for field, value in t["median_us"].items():
        close(median(s[field] for s in samples), value, file)
    deltas = t["paired_delta_us"]
    for name, a, b in (("direct_minus_native", "direct", "native"),
                       ("direct_minus_matched_split", "direct", "matched_split"),
                       ("adapted_minus_direct", "adapted", "direct"),
                       ("adapted_minus_native", "adapted", "native"),
                       ("main_after_direct_minus_native", "direct_main", "native_main")):
        close(deltas[name], median(s[a] - s[b] for s in samples), name)
    return dict(profile=x["workload"], length=x["context"], offset=ref["seed_offset"],
                layout_sha256=digest(file), **{k: x[k] for k in (
                    "query_bytes", "append_bytes", "history_bytes", "main_query_bytes", "kv_append_bytes")},
                **{k + "_us": v for k, v in {**t["median_us"], **deltas}.items()})


def verify_inputs(gpu, counters, root):
    check(gpu / "control/control.cu", "77c2db610c9015d298a661c66ed2f5ff472e6d08862eaa13bf9344d3e5e7c111")
    for task, expected in (("directa", "ba274907e0b3446b8fa00bbad29f8f90e4c9a6e7ea46a377389392def890231d"),
                           ("control", "c95b11dc7aaa7edf31e73e9f4905fa72aa0aa30fbcd56ff1ba39386714faa59f")):
        base = gpu / ("fetch-" + task) / "artifacts"
        outputs = base / "inventory/output.sha256"
        check(outputs, expected)
        for line in outputs.read_text().splitlines():
            sha, name = line.split()
            check(base / name, sha)
    manifest = digest(gpu / "directa/bundle/manifest.json")
    require(manifest == "3e814c41a2b25960c52039bb750dab870336d2ed78881f7ff1fc4e91b79dcebb", "Different writer")
    probe = gpu / "fetch-control/artifacts/data/memory_probe.csv"
    samples = read(probe)
    require(all(r["validated"] == "1" for r in samples), "Invalid memory probes")
    ports = []
    for name, size in (("l2", 16), ("dram", 512)):
        label = f"read_cg_mib{size}_c170_w16"
        v = [float(r["value"]) for r in samples if r["config_id"] == label and r["unit"] == "GB/s"]
        require(len(v) == 11 and all(isfinite(x) and x > 0 for x in v), "Incomplete same-board service")
        ports.append(dict(port=name, gbps=median(v), config=label, source_sha256=digest(probe)))
    write(root, "ports.csv", ports)
    results = []
    for p, n, o in KEYS:
        location = f"{o}/{n}/{p}/run.json"
        ref = json.loads((root / "e4/confirmed" / location).read_bytes())
        results.append(layout(gpu / "fetch-directa/artifacts/data/confirm" / location, ref, manifest))
    write(root, "layout.csv", results)
    write(root, "control.csv", list(controls(
        [gpu / f"fetch-control/artifacts/data/control{i}.csv" for i in range(1, 4)])))
    expected = set(KEYS)
    for row in read(counters):
        key = p, n, o = row["profile"], int(row["length"]), int(row["offset"])
        require(key in expected, "Unexpected or duplicate range")
        expected.remove(key)
        ref = root / f"e4/confirmed/{o}/{n}/{p}/run.json"
        check(ref, row["sha256"])
        record = json.loads(ref.read_bytes())
        source = record["requests"][0]
        require(row["ids_sha256"] == source["ids_sha256"]
                and json.loads(row["maps_sha256"]) == source["maps_sha256"]
                and row["uuid_5090"] == record["device"]["uuid"]
                and row["uuid_5080"] != row["uuid_5090"], "Different address stream or device")
        check(counters.parent / row["raw"], row["raw_sha256"])
        for port in ("l2", "dram"):
            count = int(row[port + "_bytes"])
            parts = [int(row[f"{port}_{op}_bytes"]) for op in ("read", "write")]
            require(count > 0 and min(parts) >= 0 and count == sum(parts),
                    "Invalid range counters")
    require(not expected, "Incomplete counter grid")
