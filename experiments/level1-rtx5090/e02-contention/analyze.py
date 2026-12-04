"""Derive E2 timings and residency checks from measured samples and CTA records."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as src:
            return json.load(src)
    return json.loads(path.read_text())


def stats(seq):
    q = quantiles(seq, n=10, method="inclusive")
    return dict(median=median(seq), p10=q[0], p90=q[-1], samples=len(seq))


def intervals_union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def prepare(directory):
    metadata = read(directory / "run.json")
    expected_sms = metadata["environment"]["sms"]
    repeats = metadata["repeats"]
    records = read(directory / "production_samples.json")
    production = {}
    for mode in ("A", "B", "AB", "BA"):
        selected = [r for r in records if r["mode"] == mode]
        assert {r["rep"] for r in selected} == set(range(repeats)) and len(selected) == repeats
        production[mode] = {
            "join_us": stats([r["join_us"] for r in selected]),
            "last_completion_us": stats([max(r["completion_us"].values()) for r in selected]),
            **{field: {k: stats([r[field][k] for r in selected]) for k in mode}
               for field in ("active_us", "completion_us")},
        }
        if len(mode) == 2:
            for field in ("active_us", "completion_us"):
                production[mode][field + "_ratio"] = {
                    k: production[mode][field][k]["median"] / production[k][field][k]["median"] for k in mode
                }
            production[mode]["join_div_sum_isolated"] = production[mode]["join_us"]["median"] / sum(
                production[k]["join_us"]["median"] for k in mode)
    traces = read(directory / "production_residency.json.gz")
    placement = []
    for r in traces:
        by_sm = {}
        for k, records in r["cta"].items():
            sm = defaultdict(list)
            assert len(records) == (64 if k == "A" else 256)
            for smid, start, end in records:
                assert end > start > 0
                sm[smid].append((start, end))
            by_sm[k] = sm
        entry = dict(mode=r["mode"], rep=r["rep"], sm_count={k: len(sm) for k, sm in by_sm.items()})
        if len(by_sm) == 2:
            a, b = by_sm["A"], by_sm["B"]
            entry["common_sm_count"] = len(set(a) & set(b))
            entry["same_sm_overlaps"] = sum(
                sa < eb and sb < ea for sm in set(a) & set(b) for sa, ea in a[sm] for sb, eb in b[sm]
            )
            assert entry["same_sm_overlaps"] == 0
            spans = {k: intervals_union(interval for blocks in sm.values() for interval in blocks)
                     for k, sm in by_sm.items()}
            overlap = sum(max(0, min(ea, eb) - max(sa, sb))
                          for sa, ea in spans["A"] for sb, eb in spans["B"])
            entry["device_overlap_us"] = overlap / 1000
        placement.append(entry)

    records = read(directory / "stress_samples.json")
    traces = read(directory / "stress_residency.json.gz")
    assert len(records) == len(traces) == 2 * 2 * 3 * repeats
    stress = {}
    for kind in ("topk", "gather"):
        for n in (1, 2):
            case = {}
            for mask in (1, 2, 3):
                per_launch = defaultdict(list)
                for sample, trace in zip(records, traces):
                    assert all(sample[k] == trace[k] for k in ("workload", "mma_warps", "mask", "rep"))
                    if (sample["workload"], sample["mma_warps"], sample["mask"]) != (kind, n, mask):
                        continue
                    blocks = trace["blocks"]
                    sms = {b[0][0] for b in blocks}
                    assert len(blocks) == expected_sms and len(sms) == expected_sms
                    per_sm = defaultdict(list)
                    cycles = defaultdict(list)
                    for b in blocks:
                        assert len({x[0] for x in b}) == 1
                        begin, end = min(x[2] for x in b), max(x[3] for x in b)
                        per_sm["both"].append((end - begin) / 1000)
                        roles = dict(zip(trace["roles"], b, strict=True))
                        if mask & 1:
                            per_sm["A"].append((roles[0][3] - roles[0][2]) / 1000)
                        if mask & 2:
                            mma = [roles[i] for i in range(1, n + 1)]
                            per_sm["B"].append((max(x[3] for x in mma) - min(x[2] for x in mma)) / 1000)
                            for role, warp in enumerate(mma, start=1):
                                per_sm[f"MMA{role}"].append((warp[3] - warp[2]) / 1000)
                        if len(b[0]) == 6:
                            assert all(x[5] > x[4] for x in b)
                            cycles["both"].append(max(x[5] for x in b) - min(x[4] for x in b))
                            if mask & 1:
                                cycles["A"].append(roles[0][5] - roles[0][4])
                            if mask & 2:
                                cycles["B"].append(max(x[5] for x in mma) - min(x[4] for x in mma))
                                for role, warp in enumerate(mma, start=1):
                                    cycles[f"MMA{role}"].append(warp[5] - warp[4])
                        if mask == 3:
                            overlap = min(x[3] for x in b) - max(x[2] for x in b)
                            assert overlap > 0
                            per_sm["overlap"].append(overlap / 1000)
                    per_launch["launch_us"].append(sample["launch_us"])
                    for metrics, unit in ((per_sm, "us"), (cycles, "cycles")):
                        for k, values in metrics.items():
                            per_launch[k + "_" + unit].append(median(values))
                assert len(per_launch["launch_us"]) == repeats
                case[str(mask)] = {k: stats(v) for k, v in per_launch.items()}
            paired = case["3"]
            paired["A_ratio"] = paired["A_us"]["median"] / case["1"]["A_us"]["median"]
            paired["B_ratio"] = paired["B_us"]["median"] / case["2"]["B_us"]["median"]
            stress[f"{kind}_1x{n}"] = case
    return dict(production=production, diagnostic_residency=placement, stress=stress,
                e4_held_out=dict(case="gather_1x2", results=stress["gather_1x2"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    directory = parser.parse_args().directory
    (directory / "summary.json").write_text(json.dumps(prepare(directory), indent=2) + "\n")
