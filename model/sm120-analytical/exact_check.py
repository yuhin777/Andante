"""Compare the cooperative EXACT grid alone with forced, validated control records."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from development import distribution, error, directions
import hardware
from predict import parse
from software import build
from engine import run
from probes.forced import HEADER, PATCH, cases


def study(root, h):
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    records, groups, comparisons = [], {4:[], 7:[]}, []
    for tag,b,q,k,loc,seed in cases(protocol):
        pair = []
        for passes in (4, 7):
            case = f"B1-{tag}-exact{passes}"
            raw = (root/(case+".work.json")).read_bytes()
            w = parse(json.loads(raw))
            if ((w.design,w.batch,w.rows,w.length,w.locality,w.seed) != ("B1",b,q,k*1024,loc,seed)
                    or w.fallback != {b*q-1:passes} or len(w.candidates) != b*q):
                raise ValueError(f"unexpected input for {case}")
            # The fixture restores queue state, then replays *only* EXACT.
            # No preparation or attention graph evicts its hot working set.
            nodes = [n for n in build(w,h) if n.name.startswith("exact_0")]
            nodes[0] = replace(nodes[0], deps=())
            timeline = run(nodes, h, warm=1)["timeline"]
            parts = {name:t["cycles"]/h["mhz"] for name,t in timeline.items() if name.startswith("exact_0")}
            result = json.loads((root/(case+".json")).read_text())
            env = result["environment"]
            t = result["exact"]
            samples = t["samples_us"]
            if ((result["batch"],result["rows_per_request"],result["length"],result["seed"],
                 result["locality"],result["design"],result["status"]) != (b,q,k*1024,seed,loc,"B1","ok")
                    or result["score_passes"] != passes or result["forced_row"] != b*q-1
                    or result["header_sha256"] != HEADER or result["patch_sha256"] != PATCH
                    or result["work_sha256"] != sha256(raw).hexdigest()
                    or env["sms"] != 170 or env["gpu"] != "NVIDIA GeForce RTX 5090"
                    or len(samples) != 21 or min(samples) <= 0 or median(samples) != t["median_us"]
                    or median(abs(z-median(samples)) for z in samples) != t["mad_us"] or len(parts) != 9):
                raise ValueError(f"unverified control for {case}")
            point = dict(error(case, t, sum(parts.values())), components_us=parts,
                         natural_flags=len(result["unforced_queue"]))
            records.append(point)
            groups[passes].append(point)
            pair.append(point)
        comparisons.extend(directions(pair)["pairs"])
    return dict(boundary="forced EXACT CUDA graph interval, including fused finalization",
                accepted=False, errors=records, summary=distribution(records), pairs=comparisons,
                paths={f"exact{n}":distribution(rows) for n,rows in groups.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "hardware", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = study(a.root, hardware.load(a.hardware))
    with a.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("forced", {k:round(v["mape"], 4) for k,v in report["paths"].items()})
