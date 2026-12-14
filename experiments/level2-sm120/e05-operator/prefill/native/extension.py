"""Audit a fixed-B extension separately from the five-profile policy search."""

import argparse
from pathlib import Path
import sys


def audit(bundle, uuid, model, development, freeze=None, confirm=None, through=None):
    # Import the exact staged evaluator even when running from another checkout.
    sys.path.insert(0, str(bundle.resolve()))
    import benchmark
    import evaluate as ev
    import suite

    length = benchmark.EXTRA[model]
    pins = ev.read(bundle / "package4/sources.json")
    for name in ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py",
                 "selector_trace.cpp", "selector_trace.py"):
        pins[name] = suite.digest(bundle / name)
    records = {}
    report = dict(model=model, uuid=uuid, manifest=suite.validate(bundle), records=records,
                  steady="pipeline", stages="serial", batch=8, offsets=suite.OFFSETS)

    def add(root, tier, offset):
        path = root / str(length) / model
        counts = [1] if tier == "check" else [1, 8]
        result = ev.cell(path, model, length, tier, offset, uuid, pins, counts, "one")
        ev.require(result["capacity_stop"] is None, "Incomplete fixed-B measurement")
        for prior in records.values():
            ev.require(all(prior[model][k] == result[k] for k in ("weights", "contract", "dispatch")),
                       "Pilot layer or kernel mismatch")
        raw = ev.read(path / "run.json")
        shape = raw["geometry"]
        heads, dtype = (64, "torch.uint8") if model == "ax" else (128, "torch.bfloat16")
        ev.require((shape["model"], shape["index_heads"], shape["heads"], shape["k"],
                    shape["ratio"], shape["local"], shape["rope"], shape["fp4"], raw["main_kv"])
                   == (model, 64, heads, 2048, 1, 0, 64, True, dtype), "Incorrect geometry")
        ev.require(raw["ids"]["shape"] == [1024, 2048] and
                   (path / "first.i32").stat().st_size == 1024 * 2048 * 4, "ID extent")
        ev.require(len(raw["trace"]) == len(raw["stops"]) == 128, "Incomplete tile trace")
        for i, (trace, stops) in enumerate(zip(raw["trace"], raw["stops"], strict=True)):
            pauses, merged, tails = trace
            end = length - 1024 + 8 * (i + 1)
            groups = [g for g, _ in stops]
            ev.require(pauses == len(stops) and groups == sorted(set(groups)) and
                       all(2048 < g * 16 < end and 1 <= len(sizes) <= 8 for g, sizes in stops)
                       and merged == [x for _, sizes in stops for x in sizes]
                       and all(480 <= x <= 512 for x in merged)
                       and len(tails) == 8 and all(0 <= x <= 512 for x in tails), "Selector stops")
        for req in raw["requests"]:
            v = req["validation"]
            ev.require(v["rows"] == 1024 and v["heads"] == heads and v["ids_exact"]
                       and v["mapped_support_exact"] and len(v["selected_score_bits_sha256"]) == 64
                       and v["max_abs"] >= 0, "Incomplete numeric validation")
        conv = raw["conversion"]
        ev.require(conv["appended_keys"] == 1024 and conv["heads"] == 64 and
                   conv["logical_read_bytes"] == conv["logical_write_bytes"] == 4788224,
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
    cli.add_argument("--model", choices=("ax", "dots_bf"), required=True)
    cli.add_argument("--development", type=Path, required=True)
    cli.add_argument("--freeze", type=Path)
    cli.add_argument("--confirm", type=Path)
    cli.add_argument("--through", type=int, choices=(200000, 300000, 400000))
    args = cli.parse_args()
    sys.stdout.buffer.write(audit(**vars(args)))
