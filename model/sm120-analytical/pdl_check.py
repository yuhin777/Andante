"""Post-prediction diagnostic of overlapping PDL kernel intervals on development only."""
import argparse
from hashlib import sha256
import itertools
import json
from math import isfinite
from pathlib import Path
from statistics import median


def coverage(intervals):
    """Assign each covered ns to the first observed launch spanning it."""
    end = last = -1
    periods = []
    for name, start, length in intervals:
        if min(start, length) < 0 or length == 0 or not isfinite(start + length) or start < last:
            raise ValueError("invalid or unordered CUPTI interval")
        covered = max(0, min(end, start + length) - start)
        periods.append(dict(name=name, raw_us=length, prior_us=covered, exposed_us=length-covered))
        last = start
        end = max(end, start + length)
    union = sum(x["exposed_us"] for x in periods)
    return dict(launches=periods, union_us=union, span_us=end-intervals[0][1],
                overlap_us=sum(x["prior_us"] for x in periods),
                sum_us=sum(x["raw_us"] for x in periods))


def checked_event(event):
    samples = event["samples_us"]
    if (len(samples) != 21 or any(not isfinite(x) or x <= 0 for x in samples)
            or median(samples) != event["median_us"]
            or median(abs(x-median(samples)) for x in samples) != event["mad_us"]):
        raise ValueError("invalid event series")
    return median(samples)


def summarize(arm, reference):
    if type(arm["enabled"]) is not bool or arm["observed_calls"] < 1:
        raise ValueError("missing launch attribute confirmation")
    for label in ("uninstrumented", "marked"):
        for key in ("ids_sha256", "slots_sha256", "output_sha256"):
            if arm[label]["replay_hashes"][key] != [r[key] for r in reference]:
                raise ValueError("PDL replay differs from the validated fixture")
    events = arm["kernels"]
    names = [node["kernel"] for node in arm["graph"] if node["kernel"] != "memset"]
    for name, e in zip(names, events, strict=True):
        if name not in e["symbol"] or any(len(e[k]) != 9 for k in ("samples_us", "starts_us", "streams")):
            raise ValueError("invalid CUPTI series")
    begin = names.index("rows_kernel")
    stop = names.index("fused") if "fused" in names else names.index("count_ids")
    if not begin < stop or not set(names[begin:stop]) <= {
            "rows_kernel", "score_kernel", "tau_kernel", "finalize_kernel"}:
        raise ValueError("unknown indexer launch")
    samples = []
    for r in range(9):
        if len({e["streams"][r] for e in events}) != 1:
            raise ValueError("expected a single stream")
        seq = [(n, e["starts_us"][r], e["samples_us"][r]) for n,e in zip(names, events, strict=True)]
        if seq[0][1] != 0:
            raise ValueError("missing replay origin")
        coverage(seq)
        samples.append(coverage(seq[begin:stop]))
    medians = {k:median(x[k] for x in samples) for k in ("sum_us","overlap_us","span_us","union_us")}
    for i,name in enumerate(names[begin:stop]):
        if name in ("tau_kernel","finalize_kernel"):
            medians[name] = {k:median(x["launches"][i][k] for x in samples)
                             for k in ("raw_us","prior_us","exposed_us")}
    return dict(**medians, complete_us=checked_event(arm["uninstrumented"]["complete"]),
                marked_index_us=checked_event(arm["marked"]["index"]), replays=samples)


def study(root, fresh):
    raw = Path(__file__).with_name("protocol.json").read_bytes()
    f = json.loads(raw)["development"]["fresh"]
    cases = {}
    specs = itertools.product(*(f[x] for x in ("batch","rows","context_k","locality")))
    for b,q,k,loc in specs:
        for design in ("B0","B1"):
            tag = f"{design}-b{b}-q{q}-h{k}k-{loc}"
            data = json.loads((root/(tag+".json")).read_bytes())
            original = json.loads((fresh/(tag+".json")).read_bytes())
            a,b_arm = data["arms"]
            if (data["case"] != tag or sha256(raw).hexdigest()!=data["protocol_sha256"]
                    or original["work_sha256"]!=data["work_sha256"]
                    or a["graph"]!=b_arm["graph"] or a["enabled"]==b_arm["enabled"]
                    or len(data["correctness"]) != b):
                raise ValueError("unexpected inputs or unequal arms for " + tag)
            for key in ("gpu", "uuid", "sm", "sms", "driver", "torch", "cuda", "triton",
                        "flashinfer_revision", "verified_sources"):
                if data["environment"][key] != original["environment"][key]:
                    raise ValueError("unmatched board or software " + key)
            arms = {("on" if x["enabled"] else "off"):summarize(x, original["correctness"])
                    for x in data["arms"]}
            cases[tag] = dict(**arms, first_enabled=a["enabled"], sampled=k*1024//4 > 49152)
    summary = {}
    for path in ("all", "standalone", "fused", "resident"):
        group = [c for c in cases.values() if path=="all" or path==(
            "standalone" if "finalize_kernel" in c["on"] else "fused" if c["sampled"] else "resident")]
        rows = {"count":len(group)}
        for arm in ("on","off"):
            rows[arm] = dict(overlap_us=median(c[arm]["overlap_us"] for c in group),
                             max_overlap_us=max(c[arm]["overlap_us"] for c in group),
                             overlapping=sum(c[arm]["overlap_us"] > 0 for c in group),
                             median_span_to_marker=median(c[arm]["span_us"]/c[arm]["marked_index_us"] for c in group))
        for key in ("complete_us","marked_index_us","sum_us","span_us"):
            rows[key+"_on_over_off"] = median(c["on"][key]/c["off"][key] for c in group)
        summary[path] = rows
    return dict(summary=summary, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fresh", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = study(args.root, args.fresh)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["summary"])
