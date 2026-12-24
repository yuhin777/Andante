"""Validate raw GPU observations before composing any projected latency.

Times are batch microseconds except for the isolated request-zero consumer.
Lite has a full set of layer observations. A.X-K2 repeats a sparse layer
across its stack and crosses input offsets with independent common-work seeds.
"""

import gzip
import json
import math
import sys
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path
from statistics import median

from lite.tokens import FULL_BANK, REVISION

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "level2-sm120"))
from confirmed import OFFSETS, close, require
from sm120.model.replay import checked

ROOT = Path(__file__).resolve().parents[4]

BATCHES = (1, 2, 4, 8)
LITE = (32768, 65536, 131072)
AX = (131072, 262144)
SEEDS = (1222, 1223, 1224)


@dataclass(frozen=True)
class Probe:
    model: str
    n: int
    b: int
    layer: int
    offset: int
    main: float
    layout: float
    directory: Path
    requests: list
    trace: dict | None = None


@dataclass
class Batch:
    probes: list[Probe]
    common: dict  # seed -> (prepare, finish, FFN, endpoints)
    native: dict  # policy -> stack-wide time excluding common work
    pp: int
    graph: dict | None = None

    @property
    def policy(self):
        return min(self.native, key=self.native.get)


def load(path):
    return json.loads(path.read_bytes())


def verify_inputs(root):
    """Validate both the file list and its contents, including nested Lite captures."""
    manifest = root / "SHA256SUMS"
    files = set()
    for entry in manifest.read_text().splitlines():
        digest, name = entry.split(maxsplit=1)
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve()) and path not in files,
            f"Invalid inventory entry {name}",
        )
        checked(path, digest)
        files.add(path)
    measured = {p for p in root.rglob("*") if p.suffix in {".json", ".jsonl", ".gz", ".npz"}}
    require(measured and measured <= files, f"Missing measurements in {manifest}")


def records(path, *fields):
    result = {}
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        for row in map(json.loads, stream):
            key = tuple(row[name] for name in fields)
            require(key not in result, f"Duplicate {key} in {path}")
            result[key] = row
    return result


def sample(values, count):
    require(
        len(values) == count and all(0 < x < math.inf for x in values),
        f"Expected {count} positive timings",
    )
    return median(values)


def timing(row, count=9, field="us"):
    value = sample(row["samples_us"], count)
    close(row[field], value, field)
    return value


def policies(n, b):
    selectors = ("legacy", "stream") if n <= 65536 else ("stream", "bucket")
    modes = ("batch",) if b == 1 else ("batch", "serial", "chain", "split", "barrier")
    return [f"{sel}_{mode}" for sel, mode in product(selectors, modes)]


def graphs(root, info):
    """The ID digests come from untimed passes. Timed graphs check final logits."""
    full, ids = {}, {}
    for panel in ("lite", "extra"):
        verify_inputs(root / panel)
        folder = root / panel / "validation"
        meta = load(folder / "status.json")
        require(
            meta["status"] == "passed"
            and meta["checkpoint"] == REVISION
            and (meta["blocks"], meta["reps"]) == (3, 3)
            and meta["warm"] >= 1,
            f"Incomplete full-graph panel {panel}",
        )
        require(
            meta["files"]["lite.so"] == info["so"]
            and meta["files"]["tokens.bin"] == FULL_BANK
            and meta.get("uuid") == info.get("uuid")
            and all(info[k] == meta[k] for k in ("gpu", "torch", "cuda", "triton")),
            f"Different Lite environments in {panel}",
        )
        rows = records(folder / "full.jsonl", "n", "b")
        maps = records(folder / "ids.jsonl", "n", "b", "layer")
        require(
            not (rows.keys() & full.keys()) and not (maps.keys() & ids.keys()),
            "Overlapping validation panels",
        )
        require(
            len(rows) == meta["shapes"] and set(maps) == {(*key, i) for key in rows for i in range(27)},
            "Incomplete validation layers",
        )
        full.update(rows)
        ids.update(maps)
    require(
        set(full) == {(n, b) for n, b in product(LITE, BATCHES) if n * b < 524288},
        "Expected all resident Lite graphs",
    )
    return full, ids


def full_times(row, endpoint, eligible):
    require(
        row["depth"] == 27
        and not row["fake"]
        and all(row[k] == endpoint[k] for k in ("seed", "token_sha256", "token_ids", "logit_sha256")),
        "Mismatched Lite inputs, logits or greedy output",
    )
    require(set(row["clocks"]) == set(eligible) | {"common"}, "Incomplete graph policies")
    times = {}
    for policy, capture in row["clocks"].items():
        blocks = capture["blocks_us"]
        require(
            capture["logit_sha256"] == row["logit_sha256"]
            and len(blocks) == 3
            and all(len(block) == 3 for block in blocks)
            and list(chain.from_iterable(blocks)) == capture["samples_us"],
            f"Invalid full graph {policy}",
        )
        times[policy] = timing(capture, field="median_us")
    del times["common"]
    require(times[row["best"]] == min(times.values()), "Incorrect recorded graph minimum")
    return times


def lite_batches(root, device=None):
    folder = root / "lite/out"
    info = load(folder / "info.json")
    args = info["args"]
    if device is not None and "uuid" in info:
        require(info["uuid"] == device, "Different RTX 5090 cards for Lite and AX")
    require(
        "5090" in info["gpu"]
        and info["sms"] == 170
        and info["inputs"] == FULL_BANK
        and not args["fake"]
        and args["all_ids"]
        and args["layers"] == 27
        and args["reps"] == 9,
        "Expected full-depth Lite measurements and all request maps",
    )
    full, ids = graphs(root, info)
    layers = records(folder / "components.jsonl", "n", "b", "layer")
    traces = records(folder / "traces.jsonl.gz", "n", "b", "layer")
    endpoints = records(folder / "endpoints.jsonl", "n", "b")
    require(
        set(endpoints) == set(product(LITE, BATCHES))
        and set(layers) == set(traces) == set(product(LITE, BATCHES, range(27))),
        "Incomplete Lite component matrix",
    )
    for key, ep in sorted(endpoints.items()):
        n, b = key
        require(ep["depth"] == 27 and ep["seed"] == 1204 and not ep["fake"], f"Invalid endpoints {key}")
        probes = []
        eligible = policies(n, b)
        costs = {label: 0.0 for label in eligible}
        common = [0.0, 0.0, 0.0, timing(ep["embedding"]) + timing(ep["head"])]
        for i in range(27):
            k = (*key, i)
            layer, trace = layers[k], traces[k]
            require(
                all(
                    not r["fake"] and r["weights"] == REVISION and r["seed"] == ep["seed"]
                    for r in (layer, trace)
                ),
                f"Invalid checkpoint at {k}",
            )
            if i:
                require(
                    layers[n, b, i - 1]["output_sha256"] == layer["input_sha256"],
                    f"Broken layer chain {k}",
                )
            require(
                layer["candidates"] == trace["candidates"] and set(layer["candidates"]) == set(costs),
                f"Missing Native policy at {k}",
            )
            for j, name in enumerate(("prepare", "finish", "ffn")):
                common[j] += timing(layer[name])
            for label in costs:
                costs[label] += timing(layer["candidates"][label])
            req = trace["requests"]
            require([r["request"] for r in req] == list(range(b)), f"Missing request at {k}")
            if key in full:
                require(
                    ids[k]["ids_sha256"] == trace["ids_sha256"]
                    and ids[k]["per_request_sha256"] == [r["ids_sha256"] for r in req],
                    f"Full graph and component shortlists differ at {k}",
                )
            close(trace["attn_us"], timing(trace["isolated"]), k)
            close(trace["pad_us"], timing(trace["layout"]), k)
            close(trace["displaced_us"], sample(trace["displaced_samples"], 9), k)
            probes.append(
                Probe("lite", n, b, i, ep["seed"], trace["attn_us"], trace["pad_us"], folder, req, trace)
            )
        graph = full_times(full[key], ep, eligible) if key in full else None
        yield Batch(probes, {ep["seed"]: common}, costs, 1 if graph else 2, graph)


def ax_device(path, plan):
    verify_inputs(path)
    meta = load(path / "device.json")
    require(
        meta["board"] == "5090" and meta["sms"] == 170 and meta["plan"] == plan,
        f"Wrong AX capture in {path}",
    )
    return meta


def ax_common(path, meta):
    rows = records(path / "common.jsonl", "b", "seed")
    require(set(rows) == set(product(BATCHES, SEEDS)), "Missing AX common work")
    for (b, seed), row in rows.items():
        require(row["tokens"] == b * 1024 and row["device"] == meta, "Incorrect common batch")

        us = {k: timing(row[k], 21, "median_us") for k in ("prep", "finish", "dense", "moe", "endpoint")}

        candidates = row["candidates"]
        require(
            len(candidates) == 3 and all(0 <= c["first_row_rel_l2"] < 0.12 for c in candidates),
            "Unverified expert implementations",
        )
        close(us["moe"], min(timing(c, 21, "median_us") for c in candidates), "expert minimum")
        rows[b, seed] = (
            61 * us["prep"],
            61 * us["finish"],
            us["dense"] + 60 * us["moe"],
            us["endpoint"],
        )
    return rows


def ax_times(row, b, arms):
    require(
        row["verified"]
        and row["inputs_verified"]
        and row["batch"] == b
        and row["pairs"] == 21
        and len(row["samples"]) == len(arms) * 21,
        "Incomplete Native capture",
    )
    times = {}
    for arm in arms:
        points = [x for x in row["samples"] if x["arm"] == arm]
        require(
            sorted(x["pair"] for x in points) == list(range(21)), f"Missing paired samples for {arm}"
        )
        times[arm] = sample([x["unmarked_us"] for x in points], 21)
    return times


def ax_batches(root):
    folder = root / "axnative/out"
    meta = ax_device(folder, "native")
    common = root / "axcommon/out"
    device = ax_device(common, "common")
    require(meta["uuid"] == device["uuid"], "AX components were timed on different GPUs")
    work = ax_common(common, device)
    arms = ["serial", "pipeline", "barrier", "batched"]
    for n, offset in product(AX, OFFSETS):
        inputs = load(folder / f"inputs-{n}-{offset}.json")
        req = inputs["requests"]
        require(
            len(req) == len(inputs["diff"]) == 8
            and not any(inputs["diff"])
            and inputs["device"]["uuid"] == meta["uuid"]
            and inputs["device"]["flashinfer_revision"] == "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
            and all(
                r["context"] == n and r["seed"] == 20261210 + offset + 97 * i for i, r in enumerate(req)
            ),
            "Mismatched AX workload",
        )
        solo = load(folder / f"solo-{n}-{offset}.json")
        ax_times(solo, 1, ("serial", "pipeline"))
        main = sample([s["map_attention_us"] for s in solo["samples"] if s["arm"] == "serial"], 21)
        for b in BATCHES:
            row = load(folder / f"native-{n}-{b}-{offset}.json")
            require(
                row["device"] == meta
                and row["reference_equal"]
                and row["arms"] == arms
                and (row["n"], row["offset"], row["rows"]) == (n, offset, b * 1024),
                "Invalid AX batch",
            )
            conversion = row["conversion"]
            require(
                conversion["verified"]
                and conversion["query_bytes"] == b * 1024 * 64 * 72
                and conversion["append_bytes"] == b * 1024 * 68,
                "Incorrect layout conversion",
            )
            pack = timing(conversion, 21, "median_us")
            costs = {k: 61 * v for k, v in ax_times(row, b, arms).items()}
            probe = Probe("ax", n, b, 0, offset, main, pack, folder, req[:b])
            yield Batch([probe], {s: work[b, s] for s in SEEDS}, costs, 32)
