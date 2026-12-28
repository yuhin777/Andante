"""Calibrate individual synchronous banks with the pinned NeuroSim adapter."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from neurosim import banks, build
from technology import save

ADAPTER = build.adapter_sha256()
MODEL = "38eedf926fc1a712df3627f36bb82b097ba6b9cb"


def check(spec):
    for key in ("words", "width", "mat_rows", "mat_cols", "read_rows", "write_rows", "mask_bits"):
        if type(spec[key]) is not int or spec[key] < int(key != "mask_bits"):
            raise ValueError(f"Invalid {key}")
    if spec["read_rows"] != 1 or spec["write_rows"] != 1:
        raise ValueError("A single port cannot serve multiple physical rows per cycle")
    if spec["latency"] != 1 or spec["disabled"] != "hold" or spec["reset_payload"]:
        raise ValueError("Require synchronous held output and no payload reset")
    if spec["ports"] not in ("1RW", "1R1W") or spec["collision"] != "excluded":
        raise ValueError("Require exclusive access or different rows for concurrent R/W")
    if spec["mask_bits"] and spec["width"] % spec["mask_bits"]:
        raise ValueError("Review partial write granule")
    if spec["width"] % spec["mat_cols"]:
        raise ValueError("Review padding and select wiring before binding")
    return spec


def price(spec, circuit, banks):
    check(spec)
    bank = banks.primitive(spec["words"], spec["width"], spec["mat_rows"], spec["mat_cols"],
                           spec["ports"] == "1R1W", spec["mask_bits"])
    # Retain the explicit Q distribution wire model and the half-word metadata write.
    if spec.get("role") in ("query", "metadata"):
        bank = replace(bank, role=spec["role"])
    result = {}
    for case in banks.CASES:
        m = banks.bank_cost(circuit, bank, case)
        if m["installed_bits"] != math.ceil(bank.words / bank.rows) * bank.rows * bank.width:
            raise ValueError("Installed capacity mismatch")
        for field in ("area_um2", "read_ps", "write_ps", "read_pj", "write_pj", "leakage_uw"):
            if not math.isfinite(m[field]) or m[field] <= 0:
                raise ValueError(f"Invalid model value {field}")
        if not math.isclose(m["write_fixed_pj"] + m["write_per_bit_pj"] * m["write_bits"], m["write_pj"]):
            raise ValueError("Write accounting mismatch")
        result[case] = m
    return result


SCORER_WIRES = ("key_wire", "quad_wire", "partial_wire")


def scorer_pj(model):
    """Separate scorer interconnect from actual local SRAM read and delivery."""
    if model.get("role") != "query":
        return {}
    terms = model["events"]["read"]["components_pj"]
    if not math.isclose(sum(terms.values()), model["read_pj"], rel_tol=1e-12):
        raise ValueError("Changed Q read model")
    return {k: terms[k] for k in SCORER_WIRES}


def check_geometry(spec, price):
    if (price["words"], price["width"], price["mask_grain"], price["dual"]) != (
            spec["words"], spec["width"], spec["mask_bits"], spec["ports"] == "1R1W"):
        raise ValueError(f"Price geometry does not match {spec['role']}")


def energy_pj(spec, model, events, cycles, period_ps):
    """One bank. Event prices include internal capture clock and local wiring."""
    check(spec)
    check_geometry(spec, model)
    r, w, bits = (events[key] for key in ("reads", "writes", "written_bits"))
    if any(type(x) is not int or x < 0 for x in (r, w, bits)) or max(r, w) > cycles:
        raise ValueError("Invalid access count")
    if spec["ports"] == "1RW" and r + w > cycles:
        raise ValueError("Single-port service exceeded")
    concurrent = events["concurrent_rw"]
    if type(concurrent) is not int or not max(0, r + w - cycles) <= concurrent <= min(r, w):
        raise ValueError("Concurrent activation count inconsistent with window")
    if (events["same_row_rw"] != 0 or events["max_reads_per_tick"] != int(r != 0) or
            events["max_writes_per_tick"] != int(w != 0)):
        raise ValueError("Port collision")
    if events["concurrent_rw"] and spec["ports"] == "1RW":
        raise ValueError("Concurrent single-port activation")
    grain = spec["mask_bits"] or spec["width"]
    if spec.get("role") == "metadata" and bits != 32 * w:
        raise ValueError("Expected one metadata half word per write")
    if spec.get("role") == "l2tag" and bits != 49 * w:
        raise ValueError("Expected one L2 tag way per write")
    if spec.get("role") == "tmem":
        grain = 32
    if bits % grain or not w * grain <= bits <= w * spec["width"]:
        raise ValueError("Invalid measured write enables")
    unit_read = model["read_pj"] - sum(scorer_pj(model).values())
    return dict(read=r * unit_read, write=w * model["write_fixed_pj"] + bits * model["write_per_bit_pj"],
                standby=model["leakage_uw"] * cycles * period_ps / 1e6)


def validate(model):
    expected = specs()
    if (model["mode"] != "bank-model" or model["commit"] != MODEL or model["adapter"] != ADAPTER
            or model["specs"] != expected or set(model["costs"]) != set(expected)
            or set(model["cases"]) != {"low", "nominal", "high"}):
        raise ValueError("Expected current synchronous Tag and 1024 x 104 heap prices. Regenerate banks.json with memory.py.")
    for role, rows in model["costs"].items():
        spec = model["specs"][role]
        if set(rows) != set(model["cases"]):
            raise ValueError(f"Incomplete scenarios for {role}")
        for price in rows.values():
            bits = math.ceil(spec["words"] / spec["mat_rows"]) * spec["mat_rows"] * spec["width"]
            check_geometry(spec, price)
            if price["installed_bits"] != bits or not all(
                    math.isfinite(price[k]) and price[k] > 0 for k in
                    ("read_ps", "write_ps", "read_pj", "write_pj", "area_um2", "leakage_uw")):
                raise ValueError(f"Invalid model for {role}")


def specs():
    result = {}
    for name, b in {**banks.SHARED, **banks.ENGINE}.items():
        cols, = set(b.cols)
        result[name] = check(dict(role=name, words=b.words, width=b.width,
                                  mat_rows=b.rows, mat_cols=cols, mask_bits=b.mask,
                                  read_rows=1, write_rows=1, latency=1, disabled="hold",
                                  reset_payload=False, collision="excluded",
                                  ports="1R1W" if b.dual else "1RW"))
    return result


def generate(out, source):
    if build.LOCK["commit"] != MODEL:
        raise ValueError("Unknown model revision")
    out.mkdir(parents=True)
    with TemporaryDirectory() as temp:
        circuit = banks.Circuit(build.compile_model(Path(temp), source, out))
        costs = {name: price(spec, circuit, banks) for name, spec in specs().items()}
        for m in circuit.raw.values():
            if not (math.isclose(m["node_m"], 7e-9) and m["temperature_k"] == 300
                    and math.isclose(m["vdd_v"], 0.7)):
                raise ValueError("Unexpected SRAM technology")
        save(out / "mats.json", circuit.raw)
    model = dict(commit=MODEL, adapter=ADAPTER, mode="bank-model", specs=specs(),
                 costs=costs, cases=banks.CASES)
    validate(model)
    save(out / "banks.json", model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="New model directory")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Offline NeuroSIM source directory")
    source.add_argument("--download", action="store_true", help="Fetch hash-pinned sources")
    args = p.parse_args()
    generate(args.out, args.source)
