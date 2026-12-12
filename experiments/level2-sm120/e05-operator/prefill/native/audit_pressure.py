"""Join independent pressure runs to the actual pilot bytes and dispatch on one board."""

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from dispatch import attention, dispatch
from evaluate import band, campaign, encode, norm, read, require, valid
import pressure
from pressure_ncu import parse_range
from suite import SENSITIVE, digest, validate


def addresses(raw, model, n):
    require(len(raw) == 1024*2048*4 and array("i").itemsize == 4, "Invalid int32 IDs")
    ids = array("i", raw)
    if sys.byteorder != "little":
        ids.byteswap()
    local = 128 if model == "ernie" else 0
    mapped = array("i")
    for row in range(1024):
        end = n - 1024 + row + 1
        selected = ids[row*2048:(row+1)*2048]
        require(0 <= selected[0] and selected[-1] < end-local and
                all(a < b for a, b in zip(selected, selected[1:])), "ID order or causal bound")
        mapped.extend(selected)
        mapped.extend(range(end-local, end))
    if sys.byteorder != "little":
        mapped.byteswap()
    return mapped.tobytes()


def timings(record):
    timing = record["timing"]
    require(timing["event_check"] and record["arms"] == list(pressure.ARMS), "Missing controls")
    if record["mode"] == "check":
        require("graph_us" not in timing, "Timing targets in a dry run")
        return {}
    gpu = norm(record["device"]["uuid"])
    require(all(norm(timing[k]["uuid"]) == gpu for k in ("before", "after")), "Telemetry changed")
    require((timing["rounds"], timing["warmups"]) == (21, 10), "Protocol drift")
    arms = {k: timing["graph_us"][k]["samples"] for k in pressure.ARMS}
    require(all(len(v) == 21 and all(map(valid, v)) for v in arms.values()), "Missing samples")
    out = {}
    for layout in pressure.LAYOUTS:
        ratios = [joint / max(scan, consumer) for joint, scan, consumer in zip(
            arms["joint_"+layout], arms["scan_"+layout], arms["consumer"], strict=True)]
        out[layout] = dict(joint_over_max_solo=median(ratios), paired_95=band(ratios))
    return dict(median_us={k: median(v) for k, v in arms.items()}, interference=out)


def counters(folder, record, expected):
    result = read(folder / "counters.json")
    if result["status"] == "unsupported":
        return dict(status="unsupported", reason=result["reason"])
    require(result["status"] == "collected" and set(result["arms"]) == set(expected),
            "Counter range list differs")
    rows = {}
    for arm in expected:
        file = folder / arm / f"{record['workload']}-{record['context']}-q1024" / "result.json"
        trace = read(file)
        require(trace["arms"] == [arm] and norm(trace["device"]["uuid"]) ==
                norm(record["device"]["uuid"]), "Counter identity")
        for k in ("source_hashes", "mode", "backend", "weights_sha256", "inputs_sha256", "ids_sha256",
                  "support_sha256", "output_sha256", "key_sha256", "checksum_sha256", "ctas"):
            require(trace[k] == record[k], f"Counter mismatch {file} {k}")
        raw = parse_range((folder / (arm+".csv")).read_text())
        require(raw == result["arms"][arm]["counters"], "Counter extraction mismatch")
        dram = raw["dram__bytes_op_read.sum"]
        rows[arm] = dict(dram_read_B=dram, l2_read_B=raw["l2_read_bytes"],
                         dram_write_B=raw["dram__bytes_op_write.sum"], l2_write_B=raw["l2_write_bytes"])
        if arm.startswith("scan_"):
            rows[arm]["dram_read_over_scan_offer"] = dram / record["scan_payload_bytes"]
    return dict(status="collected", traffic=rows)


def audit(root, bundle, pilot):
    seal = validate(bundle)
    require(encode(pilot) == encode(campaign(root, bundle, "pilot")), "Modified pilot report")
    stamp = read(root / "pressure.json")
    require(stamp["bundle_sha256"] == pilot["bundle_sha256"] == seal and
            stamp["check"] == pilot["check"] and pilot["phase"] == "pilot" and
            [j["returncode"] for j in stamp["jobs"]] == [0], "Inconsistent phases")
    pins = read(bundle / "package4/sources.json")
    for name in ("pressure.py", "pressure_panel.py", "operator_input.py", "dispatch.py"):
        pins[name] = digest(bundle / name)
    report = dict(check=pilot["check"], uuid=pilot["uuid"], bundle_sha256=seal, cells={})
    if (root / "counters.json").exists():
        c = read(root / "counters.json")
        require(c["bundle_sha256"] == seal and c["check"] == pilot["check"]
                and all(job["returncode"] == 0 for job in c["jobs"]), "Wrong counter bundle")
    for m, n in SENSITIVE:
        p = root / "pilot" / str(n) / m
        run = read(p / "run.json")
        ref = run["requests"][0]
        require(digest(p / "run.json") == pilot["records"][f"0/{n}"][m]["file_sha256"],
                "Pilot modified")
        raw = (p / "first.i32").read_bytes()
        require(sha256(raw).hexdigest() == ref["ids_sha256"], "Changed pilot IDs")
        support = addresses(raw, m, n)
        require(dispatch(run) == pilot["records"][f"0/{n}"][m]["dispatch"], "Pilot dispatch changed")
        expected_calls = attention(m, ref["validation"]["backend"], run["dispatch"]["kernels"])
        for q in (1024, 128):
            label = f"{m}-{n}-q{q}"
            path = root / "pressure" / label
            x = read(path / "result.json")
            require((x["workload"], x["context"], x["rows"], x["mode"], x["source_hashes"]) ==
                    (m, n, q, "check" if pilot["check"] else "measure", pins), label)
            require(norm(x["device"]["uuid"]) == norm(pilot["uuid"]) and
                    x["ctas"] == x["device"]["sms"] // 2, "Wrong device or scan geometry")
            require(all(x[k] == ref[k] for k in ("weights_sha256", "inputs_sha256", "hidden_sha256",
                    "contract", "seed")) and x["backend"] == ref["validation"]["backend"],
                    "Different source operands")
            require(x["ids_1024_sha256"] == ref["ids_sha256"] and
                    sha256(raw[-q*2048*4:]).hexdigest() == x["ids_sha256"], "Wrong rows")
            require(sha256(support[-q*(len(support)//1024):]).hexdigest() == x["support_sha256"]
                    == digest(path / "support.i32"), "KV addresses changed")
            calls = attention(m, x["backend"], x["consumer_kernels"])
            same = calls == expected_calls
            require(q < 1024 or same and x["output_sha256"] == ref["output_sha256"],
                    "Full consumer differs from pilot")
            cell = dict(same_dispatch=same, attention_calls=len(calls),
                        support_sha256=x["support_sha256"],
                        scan_offer_B=x["scan_payload_bytes"], kv_repeated_B=x["kv_repeated_bytes"],
                        **timings(x))
            if q == 1024:
                folder = root / "counters" / f"{m}-{n}"
                expected = pressure.ARMS if (m, n) == SENSITIVE[0] else pressure.ARMS[:3]
                cell["counters"] = (counters(folder, x, expected) if folder.exists()
                                    else dict(status="unverified"))
            report["cells"][label] = cell
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "bundle", "pilot", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.bundle, read(args.pilot))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
