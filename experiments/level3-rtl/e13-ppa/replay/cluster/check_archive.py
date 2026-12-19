"""Read-only regression against a verified ACT-B campaign and its parked-cluster extension."""

import argparse
import csv
import gzip
import hashlib
import math
from pathlib import Path

from actb import PHASES, check, check_map, load, manifest, technology
from compare import compare, reduce_arm
from windows import check_banks, definition


def verify(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        check(path.is_relative_to(root.resolve()) and technology.digest(path) == digest, name)


def evidence(root, mode, tag):
    paths = list((root / "results").glob(f"*-{mode}-{tag}-*/results/artifacts/evidence"))
    check(len(paths) == 1, f"expected one {mode} job for {tag}")
    return paths[0]


def uncompressed(path):
    with gzip.open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def same_numbers(actual, expected, key):
    if isinstance(actual, dict):
        check(actual.keys() == expected.keys(), key)
        for k, v in actual.items():
            same_numbers(v, expected[k], f"{key}/{k}")
    elif actual is None:
        check(expected in ("", None), key)
    elif isinstance(actual, str):
        check(actual == expected, key)
    else:
        check(math.isclose(actual, float(expected), rel_tol=2e-8, abs_tol=2e-9),
              f"{key} differs from the reference")


def archived_arm(actb, active, arm, tag):
    cap = evidence(actb, "cap", tag)
    event = evidence(actb, "event", tag)
    price = evidence(actb, "price", tag)
    idle = evidence(active, "idle", tag)
    model = actb / "tools/reference/banks.json"
    events = dict(pair=event, stage=event / "stage", idle=idle)
    prices = dict(pair=price, stage=price / "stage", idle=idle)
    w = definition(cap)
    check_map(arm, load(event / "summary.json"), event / "mapped.json", model, event / "repair.json")
    check(manifest(load(cap / "ports.json")) == load(event / "pins.json"), "capture ports")
    check(uncompressed(cap / "cluster.bin.gz") == w["trace_sha256"], "capture digest")
    ref = load(event / "stage/window.json")
    check(ref["start"] == w["first"] and ref["limit"] == w["limit"]
          and ref["launches"] == w["launches"], "archived cuts")
    for key in ("pair", "stage"):
        check_banks(cap, events[key] / "banks.tsv", key)

    # Legacy idle is a separate continuation job. Authenticate its parent and
    # all three repeated block receipts before adapting the older file layout.
    link = load(idle / "bound.json")
    check(link["parent"] == technology.digest(actb / "SHA256SUMS") and link["arm"] == tag,
          "wrong parent campaign")
    receipts = {k: load(d / "measure.json") for k, d in events.items()}
    parked = receipts["idle"]
    begin = parked["parent_steps"] + parked["warmup"]
    check(len(parked["windows"]) == 3, "missing repeated blocks")
    for i, block in enumerate(parked["windows"], 1):
        limit = begin + parked["steps"]
        check(block == dict(block=i, begin=begin, limit=limit, tc=parked["tc_sha256"],
                            banks=parked["bank_sha256"]), "idle block discrepancy")
        check(technology.digest(idle / f"banks{i}.tsv") == block["banks"], "idle events")
        begin = limit
    parked["stability_sha256"] = technology.digest(idle / "stability.tsv")
    parked["trace_sha256"] = receipts["pair"]["trace_sha256"]
    for k, r in receipts.items():
        tc = "idle1.tc.gz" if k == "idle" else "activity.tc.gz"
        check(uncompressed(events[k] / tc) == r["tc_sha256"], f"{k} activity")
        files = (load(idle / "input.json")["files"] if k == "idle"
                 else load(event / "inputs.json")["inputs"])
        r["bank_model_sha256"] = files["banks.json"]

    data = reduce_arm(arm, w, event / "summary.json", event / "pins.json", event / "caps.txt",
                      model, events, prices, receipts, saif_only=True)
    refs = [actb / "analysis" / arm / filename for filename in ("ledger.json", "stage-ledger.json")]
    refs.append(active / "analysis" / arm / "idle.json")
    for k, path in zip(PHASES, refs, strict=True):
        expected = load(path)
        actual = data["ledgers"][k]
        for field in ("steps", "netlist", "graph", "tc_sha256", "terms_uJ", "owners_uJ",
                      "owner_terms_uJ", "total_uJ", "dynamic_uJ", "leakage_uJ", "total_mW"):
            same_numbers(actual[field], expected[field], f"{arm}/{k}/{field}")
    return data


def check_table(rows, path):
    keys = ("arm", "window", "unit") if "arm" in rows[0] else ("window", "unit")

    def index(row):
        return tuple(row[k] for k in keys)

    with path.open() as stream:
        expected = {index(r): r for r in csv.DictReader(stream)}
    actual = {index(r): r for r in rows}
    check(len(rows) == len(actual), "duplicate table rows")
    # The original decomposition also includes overlapping aggregate groups.
    if "arm" in keys:
        check(actual.keys() == expected.keys(), f"unit mismatch in {path.name}")
    for key, row in actual.items():
        for field, value in row.items():
            if field not in ("basis", "launch"):
                same_numbers(value, expected[key][field], f"{key}/{field}")
    print(f"PASS {path.name} ({len(rows)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actb", type=Path)
    parser.add_argument("active", type=Path)
    args = parser.parse_args()
    verify(args.actb)
    verify(args.active)
    arms = {arm: archived_arm(args.actb, args.active, arm, tag)
            for arm, tag in (("native", "n"), ("andante", "o"))}
    for name, rows in compare(arms).items():
        file = "decomposition" if name == "savings" else name
        check_table(rows, args.active / "analysis" / f"{file}.csv")
