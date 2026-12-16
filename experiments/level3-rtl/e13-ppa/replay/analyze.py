"""Audit paired digital activity, price bank events and separate physical assumptions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import re

PS = 3333
VOLTS = 0.70
LOAD_FF = 3.898
# These wires do not belong to the array interior. Estimate them separately.
TRANSPORT = {"key_wire", "partial_wire", "quad_wire", "delivery_wire"}
FIELDS = ("internal", "switching", "leakage", "total")


def load(path):
    return json.loads(path.read_bytes())


def confirm(path, checksum):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"checksum mismatch for {path}")


def banks(path, counts, costs, steps, inventory):
    events = defaultdict(Counter)
    for line in path.read_text().splitlines():
        role, *fields = line.split()
        reads, writes, bits, both = map(int, fields)
        assert 0 <= both <= min(reads, writes)
        assert both == 0 or role == "masks"
        assert reads + writes - both <= steps
        assert bits == costs[role]["nominal"]["write_bits"] * writes
        events[role].update(reads=reads, writes=writes, concurrent=both, banks=1)
    assert {k: e["banks"] for k, e in events.items()} == inventory
    exp = {
        "query": (counts["query_read"], counts["q_wr"]),
        "metadata": (counts["metadata_read"], counts["weight_wr"] + counts["scale_wr"]),
        "key": (counts["key_read"], counts["key_write"]),
        "candidate": (counts["candidate_reads"], counts["candidate_writes"]),
        "masks": (counts["masks_read"], counts["masks_write"]),
    }
    assert {k: (e["reads"], e["writes"]) for k, e in events.items()} == exp
    prices = {}
    for scenario in ("low", "nominal", "high"):
        table = {}
        for role, e in events.items():
            view = costs[role][scenario]
            p = Counter()
            for action in ("read", "write"):
                event = view["events"][action]
                per_cycle = e[action + "s"] / steps
                terms = event["components_pj"]
                p[action] = per_cycle * math.fsum(
                    v for k, v in terms.items() if k not in TRANSPORT
                )
                p["included_clock"] += per_cycle * event["included_capture_clock_pj"]
            p["leakage"] = view["leakage_uw"] * PS * 1e-6 * e["banks"]
            p["total"] = p["read"] + p["write"] + p["leakage"]
            p["extra_ungated_clock"] = (
                view["ungated_internal_clock_pj"] * e["banks"] - p["included_clock"]
            )
            assert p["extra_ungated_clock"] >= -1e-9
            table[role] = dict(p)
        prices[scenario] = table
    return dict(events=events, prices=prices)


def graph(folder, tech, info):
    io = load(folder / "ports.json")
    pi, po = set(io["inputs"]), set(io["outputs"])
    assert not pi & po and io["clock"] in pi
    assert len(po) + io["constant_output_bits"] == 691
    nets = {}
    for line in gzip.open(folder / "nets.tsv.gz", "rt"):
        n, cell, group, cap, fan = line.split()
        n = int(n)
        assert n not in nets and (cell == "port") == (n in pi)
        nets[n] = (cell, group, float(cap), int(fan))
    owners = nets.keys() - pi
    assert po <= owners and pi <= nets.keys()
    assert len(owners) + len(io["banks"]) == info["cells"] + info["buffers"]
    assert sum(nets[n][0].startswith("DFF") for n in owners) == info["flops"]
    area = math.fsum(tech["area_um2"][nets[n][0]] for n in owners)
    assert abs(area - io["area_um2"]) < 1e-5
    assert abs(area - info["area_um2"] - info["buffers_um2"]) < 1e-5
    return io, nets, owners


def analyze(folder, graph_data, meta, model, info):
    io, nets, owners = graph_data
    steps = meta["end"] - meta["begin"]
    ids = load(folder / "id.json")
    hashes = ids["sha256"]
    assert (
        hashes["rx.v"] == io["receiver_sha256"]
        and hashes["graph"] == io["graph_sha256"]
    )
    assert (
        ids["steps"] == steps
        and ids["duration_ps"] == steps * PS
        and ids["gates"] == len(owners)
    )

    def text(name):
        b = gzip.decompress((folder / (name + ".gz")).read_bytes())
        assert hashlib.sha256(b).hexdigest() == hashes[name]
        return b.decode()

    header, body = text("annotated.rpt").split("Annotated pins:\n")
    assert header.split() == ["saif", str(ids["annotated"]), "unannotated", "0"]
    pins = [l.split()[1] for l in body.splitlines() if l.split()[0] == "saif"]
    assert len(set(pins)) == len(pins) == ids["annotated"]
    assert {int(p[1 : p.index("/")]) for p in pins if "/" in p} == owners
    assert {p for p in pins if "/" not in p} == {
        "clk" if n == io["clock"] else f"n{n}" for n in io["inputs"] + io["outputs"]
    }
    log = (folder / "sta.log").read_text()
    assert not re.search(r"Error|Fatal", log)
    assert all(
        line.startswith("Warning 1212: ../lib/SIMPLE.lib")
        for line in log.splitlines()
        if "Warning" in line
    )
    po = set(io["outputs"])
    observed_outputs = set(pins)
    charge = Counter()
    tally = [tuple(map(int, line.split())) for line in text("tc").splitlines()]
    assert tally[0] == (0, 0) and tally[1] == (0, steps)
    for n, (cell, group, cap, bank_fan) in nets.items():
        tc, high = tally[n]
        assert 0 <= tc <= steps and 0 <= high <= steps
        if n == io["clock"]:
            tc = 2 * steps
        unit = 0.5 * VOLTS**2 * tc / steps * 1e-3
        if n in owners:
            charge["estimated_switching"] += unit * (cap + LOAD_FF * (n in po))
            charge["driver_tc"] += tc
            # These are the only accepted standard-cell output names.
            assert (
                f"g{n}/QN" if cell.startswith("DFF") else f"g{n}/Y"
            ) in observed_outputs
        else:
            charge[group] += unit * cap
        # The bank Liberty view assigns 1 fF per input on the storage boundary.
        charge["bank_inputs"] += unit * bank_fan
    parts = defaultdict(Counter)
    seen = set()
    for row in text("cells.rpt").splitlines()[3:]:
        *values, g = row.split()
        n = int(g[1:])
        assert g.startswith("g") and n in owners and n not in seen and len(values) == 4
        seen.add(n)
        cell, group = nets[n][:2]
        kind = (
            "ff"
            if cell.startswith("DFF")
            else "buffer" if cell.startswith("BUF") else "other"
        )
        for key, v in zip(FIELDS, values):
            value = float(v) * PS
            assert math.isfinite(value)
            for label in ("all", group, kind):
                parts[label][key] += value
    assert seen == owners
    (line,) = [
        s
        for s in (folder / "power.rpt").read_text().splitlines()
        if s.startswith("Total")
    ]
    prices = dict(zip(FIELDS, [float(x) * PS for x in line.split()[1:5]]))
    residual = {k: parts["all"][k] - v for k, v in prices.items()}
    assert max(map(abs, residual.values())) < 0.002, residual
    charge["switching_residual"] = charge["estimated_switching"] - prices["switching"]
    assert abs(charge["switching_residual"]) <= 0.01 * prices["switching"], charge
    memory = banks(folder / "banks.tsv", meta["counters"], model, steps, info["banks"])
    loaded = prices["total"] + sum(
        charge[k] for k in ("in", "ram", "clock", "bank_inputs")
    )
    scenarios = {}
    for k, table in memory["prices"].items():
        common = math.fsum(b["total"] for b in table.values())
        extra = math.fsum(b["extra_ungated_clock"] for b in table.values())
        scenarios[k] = dict(
            bank=common,
            total=loaded + common,
            all_capture_clocks=loaded + common + extra,
            tile_uJ=(loaded + common) * steps * 1e-6,
        )
    return dict(
        steps=steps,
        pin_records=len(pins),
        cells=len(seen),
        digital=prices,
        groups=parts,
        errors=residual,
        charges=charge,
        loaded=loaded,
        storage=memory,
        scenarios=scenarios,
    )


def main(src, results, bank_model, output, bank_sha256):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    record = load(results / "run.json")
    assert record["state"] == "succeeded" and record["exit_code"] == 0
    for name, row in record["source_files"].items():
        confirm(src / name, row["sha256"])
    manifest = load(results / "artifact-manifest.json")
    assert manifest["status"] == "verified"
    for name, row in manifest["files"].items():
        confirm(results / "artifacts" / name, row["sha256"])
    confirm(bank_model, bank_sha256)
    model = load(bank_model)["costs"]
    evidence = results / "artifacts/evidence"
    job = load(src / "job.json")
    tech = load(evidence / "technology.json")
    assert tech["voltage_v"] == VOLTS and tech["temperature_c"] == 25
    arms = {}
    assert set(job["runs"]) == {"c12", "quad"}
    for arm, info in job["runs"].items():
        assert (
            abs(
                sum(
                    model[k]["nominal"]["area_um2"] * v
                    for k, v in info["banks"].items()
                )
                - info["bank_um2"]
            )
            < 1e-5
        )
        arms[arm] = graph(evidence / arm, tech, info)
    pairs = {}
    for case in job["cases"]:
        meta = load(src / (case + ".json"))
        for seed in job["seeds"]:
            name = f"{case}-{seed}"
            pair = pairs[name] = {
                a: analyze(evidence / a / name, g, meta, model, job["runs"][a])
                for a, g in arms.items()
            }
            a, b = pair["c12"], pair["quad"]
            assert a["storage"] == b["storage"]
            print(
                name, "cycles", a["steps"], "pins", a["pin_records"] + b["pin_records"]
            )
            for key, x, y in [
                ("digital", a["digital"]["total"], b["digital"]["total"]),
                ("loaded", a["loaded"], b["loaded"]),
            ] + [
                (k, a["scenarios"][k]["total"], b["scenarios"][k]["total"])
                for k in a["scenarios"]
            ]:
                print(f"{key} pJ/cycle {x:.6f} -> {y:.6f} saving {100*(1-y/x):.4f}%")
    output.write_text(
        json.dumps(
            dict(
                period_ps=PS,
                units="pJ/cycle unless labeled",
                bank_sha256=bank_sha256,
                pairs=pairs,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("src", "results", "bank_model", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--bank-sha256",
        required=True,
        help="Trusted SHA-256 of the price table used for mapping",
    )
    main(**vars(parser.parse_args()))
