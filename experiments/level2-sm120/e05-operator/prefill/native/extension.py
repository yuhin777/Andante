"""Audit fixed-concurrency confirmations independently of the original policy search."""

import argparse
from pathlib import Path
import sys
from typing import NamedTuple


class Fixture(NamedTuple):
    index_heads: int
    heads: int
    k: int
    ratio: int
    local: int
    rope: int
    kv: str


# local is excluded from the candidate range. CSA also reads a separate local window.
FIXTURES = {
    "csa": Fixture(64, 64, 512, 4, 0, 64, "torch.uint8"),
    "glm": Fixture(32, 64, 512, 4, 0, 0, "torch.uint8"),
    "ernie": Fixture(64, 64, 2048, 1, 128, 64, "torch.bfloat16"),
    "kimi": Fixture(32, 96, 2048, 1, 0, 64, "torch.bfloat16"),
    "mistral": Fixture(32, 64, 2048, 1, 0, 64, "torch.uint8"),
    "ax": Fixture(64, 64, 2048, 1, 0, 64, "torch.uint8"),
    "dots_bf": Fixture(64, 128, 2048, 1, 0, 64, "torch.bfloat16"),
}
BATCHES = {131072: 4, 262144: 8, 524288: 8, 1048576: 8}
ORIGINAL = {"ax": 262144, "dots_bf": 524288}
NEW_SHAPES = tuple((m, n) for n in BATCHES for m in FIXTURES
                   if n == 1048576 or (m in ORIGINAL and n != ORIGINAL[m]))


def check_geometry(raw):
    name = raw["workload"]
    if name not in FIXTURES:
        raise ValueError(f"Unknown E5 fixture {name}")
    f = FIXTURES[name]
    g = raw["geometry"]
    if (g["model"] != name or g["fp4"] is not True
            or (g["index_heads"], g["heads"], g["k"], g["ratio"], g["local"],
                g["rope"], raw["main_kv"]) != f
            or (name == "csa" and g["window"] != 128)):
        raise ValueError(f"Incorrect geometry for {name}")
    return f


def numeric_request(req, f):
    v = req["validation"]
    if v["rows"] != 1024:
        return False
    if req["workload"] != "csa":
        return v["heads"] == f.heads and v["ids_exact"] and v["mapped_support_exact"]
    attention, lse = v["attention"], v["lse"]
    return (v["ids_sha256"] == req["ids_sha256"] and v["slots_sha256"] == req["maps_sha256"]["compressed"]
            and v["output_sha256"] == req["output_sha256"] and len(req["lse_sha256"]) == 64
            and lse["base"] == 2 and 0 <= lse["max_abs"] <= lse["atol"] == 1e-5
            and attention["elements"] == 1024 * f.heads * 512
            and attention["fp8_weight_bound_violations"] == 0
            and attention["relative_rms"] <= attention["relative_rms_limit"] == .05
            and attention["archive_tolerance_misses"] / attention["elements"]
            <= attention["archive_miss_fraction_limit"] == .0001)


def check_trace(raw, f):
    if len(raw["trace"]) != 128 or len(raw["stops"]) != 128:
        raise ValueError("Incomplete tile trace")
    for i, (trace, stops) in enumerate(zip(raw["trace"], raw["stops"], strict=True)):
        pauses, merged, tails = trace
        end = (raw["context"] - 1024 + 8 * (i + 1) - f.local) // f.ratio
        groups = [g for g, _ in stops]
        if not (pauses == len(stops) and groups == sorted(set(groups)) and
                all(type(g) is int and f.k < g * 16 < end and 1 <= len(sizes) <= 8
                    for g, sizes in stops) and merged == [x for _, sizes in stops for x in sizes]
                and all(type(x) is int and 480 <= x <= 512 for x in merged)
                and len(tails) == 8 and all(type(x) is int and 0 <= x <= 512 for x in tails)):
            raise ValueError(f"Invalid selector stops for tile {i}")


def audit(bundle, uuid, model, development, freeze=None, confirm=None, through=None, context=None):
    # Import the exact staged evaluator even when running from another checkout.
    sys.path.insert(0, str(bundle.resolve()))
    try:
        import evaluate as ev
        import suite
    finally:
        sys.path.pop(0)
    for module in (ev, suite):
        script = Path(module.__file__)
        ev.require(script.read_bytes() == (bundle / script.name).read_bytes(),
                   "E5 auditor differs from the staged reference")

    length = context if context is not None else ORIGINAL.get(model)
    ev.require(length in BATCHES, "Specify a supported final context")
    batch = BATCHES[length]
    pins = ev.read(bundle / "package4/sources.json")
    for name in ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py",
                 "selector_trace.cpp", "selector_trace.py"):
        pins[name] = suite.digest(bundle / name)
    records = {}
    report = dict(model=model, uuid=uuid, manifest=suite.validate(bundle), records=records,
                  steady="pipeline", stages="serial", batch=batch, offsets=suite.OFFSETS)

    def add(root, tier, offset):
        path = root / str(length) / model
        counts = [1] if tier == "check" else [1, batch]
        result = ev.cell(path, model, length, tier, offset, uuid, pins, counts, "one")
        ev.require(result["capacity_stop"] is None, "Incomplete fixed-B measurement")
        for prior in records.values():
            ev.require(all(prior[model][k] == result[k] for k in ("weights", "contract", "dispatch")),
                       "Pilot layer or kernel mismatch")
        raw = ev.read(path / "run.json")
        ev.require(raw["device"]["flashinfer_revision"] == "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee",
                   "Changed FlashInfer revision")
        f = check_geometry(raw)
        ev.require(raw["ids"]["shape"] == [1024, f.k] and
                   (path / "first.i32").stat().st_size == 1024 * f.k * 4, "ID extent")
        check_trace(raw, f)
        for req in raw["requests"]:
            v = req["validation"]
            ev.require(req["workload"] == model and req["context"] == length and numeric_request(req, f)
                       and len(v["selected_score_bits_sha256"]) == 64
                       and (v["attention"] if model == "csa" else v)["max_abs"] >= 0,
                       "Incomplete numeric validation")
        conv = raw["conversion"]
        appended = 1024 // f.ratio
        payload = 1024 * f.index_heads * 72 + appended * 68
        ev.require(conv["appended_keys"] == appended and conv["heads"] == f.index_heads and
                   conv["logical_read_bytes"] == conv["logical_write_bytes"] == payload,
                   "Recurring layout extent")
        records[f"{offset}/{length}"] = {model: result}
        ev.independent(records)

    add(development / "check", "check", 100000)
    add(development / "pilot", "pilot", 0)
    if confirm is not None:
        ev.require(freeze is not None and freeze.read_bytes() == ev.encode(report),
                   "Development archive differs from the frozen pilot")
        report["freeze_sha256"] = suite.digest(freeze)
        for offset in suite.OFFSETS:
            add(confirm / str(offset), "confirm", offset)
            if offset == through:
                break
    return ev.encode(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--uuid", required=True)
    cli.add_argument("--model", choices=FIXTURES, required=True)
    cli.add_argument("--context", choices=BATCHES, type=int)
    cli.add_argument("--development", type=Path, required=True)
    cli.add_argument("--freeze", type=Path)
    cli.add_argument("--confirm", type=Path)
    cli.add_argument("--through", type=int, choices=(200000, 300000, 400000))
    args = cli.parse_args()
    sys.stdout.buffer.write(audit(**vars(args)))
