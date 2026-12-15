"""Compute matched local energies without substituting a complete SRAM price."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics

from held import CUTS, prepare
from lane import MODES, RAILS, expected


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def group(path):
    data = [json.loads(line) for line in (path / "data.jsonl").read_text().splitlines()]
    assert data and len(set(row["key"] for row in data)) == len(data)
    return data


def counts(path):
    cnt = Counter()
    with (path / "pairs.csv").open() as stream:
        for r in csv.DictReader(stream):
            q, k = int(r["q"]), int(r["k"])
            cnt[q, (int(bool(k & 6)) << 1) | (k & 1)] += int(r["count"])
    live = json.loads((path / "profile.json").read_text())["events"]["live"]
    assert set(cnt) == {(q, b) for q in range(16) for b in range(4)}
    assert sum(cnt.values()) == live * 128
    return cnt


def evaluate(matrix, six, workload):
    result = {"units": "fJ per live D32 in the sampled window", "modes": {}, "profiles": {}}
    decks = group(matrix) + group(six)
    tables = {}
    for mode in MODES:
        rows = [d for d in decks if d["cfg"]["mode"] == mode]
        tbl = {(d["cfg"]["q"], d["cfg"]["b"]): d for d in rows}
        assert len(tbl) == len(rows) == 64
        assert all(r["cfg"] == dict(mode=mode, q=q, b=b, pin=True)
                   for (q, b), r in tbl.items())
        fail = [r["key"] for r in rows if not r.get("valid")]
        result["modes"][mode] = dict(fail=fail, errors=sum("error" in r for r in rows))
        if fail:
            continue
        tables[mode] = tbl
        result["modes"][mode].update(
            wait_ps=max(r["delay_ps"] for r in rows),
            store_v=min(r["store_v"] for r in rows),
            aperture_v=min(min(r["aperture_v"]) for r in rows),
            precharge_v=min(r["precharge_v"] for r in rows))
    assert {"near", "split", "clamp", "ordinary", "six", "sixnear"} <= tables.keys()
    for name in ("csa", "dots3", "uniform"):
        cnt = (Counter({key: 1 for key in tables["near"]})
               if name == "uniform" else counts(workload / name))
        n = sum(cnt.values()) / 32
        profile = dict(d32=n, by_mode={})
        for mode, tbl in tables.items():
            def avg(fn):
                return sum(cnt[key] * fn(r) for key, r in tbl.items()) / n
            rail = {a: avg(lambda r: r["energy_fj"][a]) for a in RAILS}
            e = avg(lambda r: r["total_fj"])
            assert abs(sum(rail.values()) - e) < 1e-6
            profile["by_mode"][mode] = dict(rails=rail, total=e)
        ref = profile["by_mode"]["near"]["total"]
        for mode, data in profile["by_mode"].items():
            delta = data["total"] - ref
            data.update(delta=delta, fraction=delta / ref, break_even_switched_fF=delta/.7**2)
            if name != "uniform":
                data["delta_window_uJ"] = delta * n * 1e-9
        result["profiles"][name] = profile
    for mode in ("split", "clamp"):
        diff = {key: r["total_fj"] - tables["near"][key]["total_fj"]
                for key, r in tables[mode].items()}
        result["modes"][mode].update(negative_deltas=sum(x < 0 for x in diff.values()),
                                     min_delta_lane_fj=min(diff.values()),
                                     max_delta_lane_fj=max(diff.values()))
    return result


def held(path, workload):
    rows = group(path)
    spec = json.loads((path / "draws.json").read_text())
    assert spec == json.loads(json.dumps(prepare(workload, len(spec["csa"]["samples"]))))
    table = {r["key"]: r for r in rows}
    out = {}
    for name, item in spec.items():
        obs = item["samples"]
        out[name] = {"draws": len(obs), "population": item["population"], "cuts": {}}
        data = {}
        for mode in CUTS:
            subset = [table[f"{mode}-{i}-{q}-{k}"] for i, q, k in obs]
            errors = [r["key"] for r in subset if not r.get("valid")]
            if errors:
                out[name]["cuts"][mode] = {"excluded": errors}
                continue
            for r, (i, q, b) in zip(subset, obs):
                assert r["cfg"] == dict(mode=mode, q=q, b=b, old=[i,b], pin=True)
            data[mode] = [r["total_fj"] * 32 for r in subset]
            sense = {rail: statistics.mean(r["energy_fj"][rail] * 32 for r in subset)
                     for rail in (*RAILS, "latch", "pulse")}
            out[name]["cuts"][mode] = dict(mean_fj=statistics.mean(data[mode]), rails=sense,
                                          wait_ps=max(r["delay_ps"] for r in subset))
        for mode in ("clamp", "split"):
            if mode not in data or "near" not in data:
                continue
            delta = [x-y for x, y in zip(data[mode], data["near"])]
            out[name]["cuts"][mode].update(
                delta_fj=statistics.mean(delta), sample_se_fj=statistics.stdev(delta)/len(delta)**.5,
                fraction=statistics.mean(delta) / statistics.mean(data["near"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", type=Path)
    p.add_argument("matrix", type=Path)
    p.add_argument("six", type=Path)
    p.add_argument("--held", type=Path)
    a = p.parse_args()
    res = evaluate(a.matrix, a.six, a.workload)
    paths = [a.matrix, a.six]
    if a.held:
        res["held"] = held(a.held, a.workload)
        paths.append(a.held)
    res["inputs"] = {k.name: digest(k / "data.jsonl") for k in paths}
    print(json.dumps(res, indent=2, allow_nan=False))
