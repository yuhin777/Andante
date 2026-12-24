"""Replay the last service step of the frozen 5080 and 5090 transfer experiments.

Run from the repository root with the historical level2-sm120 archive and a new
output directory. No CUDA runtime, counter measurements, or cache rerun required.
Native inputs use the frozen predicted traffic of the final cache iteration.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import tempfile


MODES = ("joint", "plus25", "minus25")
ARMS = ("i", "a", "wall")
SIZE = {"matched": 8, "hybrid": 14, "pressure": 29, "native": 56}
HEADER = Path("sm120/model/v11/ports.hpp")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Evidence:
    """Check every consumed file against the experiment's original ledger."""

    def __init__(self, archive):
        self.root = archive
        self.expected = {}
        self.used = {}
        for name, sha in (("e05-operator", "47649edb33a7b143b8e6b57117a0ef2f6c2b2c04f84cbe37c9dfab6075657788"),
                          ("e07-design-space", "b7921254462b5e58de002f2858484580a60cd9a9e9bb85dfa1f29484714acb9e")):
            base = archive/name/"results/20261224-v11-transfer"
            ledger = base/"archive.sha256"
            check(digest(ledger) == sha, ledger)
            for line in ledger.read_text().splitlines():
                h, f = line.split("  ", 1)
                self.expected[base/f] = h
            if name == "e05-operator":
                self.operator = base
            else:
                self.model = base

    def file(self, path):
        if path not in self.used:
            sha = digest(path)
            check(self.expected[path] == sha, path)
            self.used[path] = sha
        return path

    def csv(self, path):
        with self.file(path).open() as f:
            return list(csv.DictReader(f))

    def doc(self, path):
        return json.loads(self.file(path).read_bytes())


def durations(rows, modes, n):
    """Recompute medians from device release/completion events with no outlier removal."""
    groups = defaultdict(dict)
    for r in rows:
        rep = int(r["rep"])
        if rep < 0 or r["mode"] not in modes:
            continue
        key = r["case"], r["mode"]
        names = "i0 i1 a0 a1" if "i0" in r else "ib ie ab ae"
        i, j, a, b = (int(r[x]) for x in names.split())
        start = min(i, a) if j and b else max(i, a)
        check(rep not in groups[key] and j >= i and b >= a, key)
        groups[key][rep] = (j-i, b-a, max(j, b)-start, int(r.get("lag", r.get("lag_ns"))))
    check(all(set(v) == set(range(n)) for v in groups.values()), "incomplete repeats")
    check(all(len({x[3] for x in v.values()}) == 1 for v in groups.values()), "lag drift")
    return {k: tuple(map(median, zip(*v.values()))) for k, v in groups.items()}


def inputs(data, board, tag):
    """Prepare one pair per programmed release before opening any paired events."""
    src, dst = data.operator, data.model
    target = board == "5090"
    native = tag == "native"
    rates = dst/("nativepred5090" if target else "nativepred")
    meta = data.doc(rates/"manifest.json")
    sms, l2, dram = (meta[k] for k in ("sms", "l2", "dram"))
    check(sms == (170 if target else 84), board)
    if native:
        folder = src/("native/target" if target else "native")
        solo = folder/"s1/artifacts/out"
        pairs = folder/"j1/artifacts"/("out/joint" if target else "out")/"time/events.csv"
        repeats = 21 if target else 5
        plan = [r for r in data.csv(solo/"solos.csv") if r["mode"] == "I"]
        times = durations(data.csv(solo/"time/events.csv"), ("I", "A"), repeats)
        edges = data.doc(dst/"nativekit/solo-kernels.json")
        partition = {(r["key"], r["n_i"], r["fan"]): times[r["case"], "A"][1]
                     for r in plan if r["policy"] == "green"}
        cut = data.doc(rates/"cut.json")
        for path in (solo/"solos.csv", rates/"predictions.csv"):
            sha = digest(data.file(path))
            check(cut[path.name if path.parent == solo else "predictions_sha256"] == sha
                  and meta[path.stem] == sha, path)
        pred = rates/"predictions.csv"
    else:
        if target:
            run = {"pressure": "press-a", "hybrid": "hybrid-b", "matched": "matched-a"}[tag]
            folder = src/"target"/("v11xf5090-"+run)
        else:
            run = {"pressure": "pressure/v11xf-press-b", "hybrid": "hybrid/v11xf-hybrid-c",
                   "matched": "hybrid/v11xf-matched-a"}[tag]
            folder = src/run
        folder = folder/"archive/artifacts/out"
        pressure = tag == "pressure"
        pairs = folder/("pairs.csv" if pressure else "joint.csv")
        solo = folder/("solos.csv" if pressure else "solo.csv")
        pred = folder/"predictions.csv"
        lock = data.doc(folder/"freeze.json")["files"] if pressure else data.doc(folder/"cut.json")["hashes"]
        for path in (folder/"plan.csv", solo, pred, folder/"device.json"):
            check(digest(data.file(path)) == lock[path.name], path)
        check(data.doc(folder/"device.json")["sms"] == sms, folder)
        plan = data.csv(folder/"plan.csv")
        repeats = 21
        times = durations(data.csv(solo), ("I", "A"), repeats)
    frozen = {(r["case"], r["mode"], r["variant"]): r for r in data.csv(pred)
              if r["mode"] in MODES and r["variant"] == "dual"}
    check(len(plan) == SIZE[tag] and len(times) == 2*len(plan)
          and len(frozen) == len(MODES)*len(plan), (board, tag))
    for r in plan:
        case = r["case"]
        ti, ta = times[case, "I"][0], times[case, "A"][1]
        if native:
            ni = int(r["n_i"])
            na = sms-ni
            reduced = partition[r["key"], r["n_i"], r["fan"]]
            pi, pa = int(r["pilot_i_ns"]), int(r["pilot_a_ns"])
        else:
            ni, na = int(r["bi"]), int(r["ba"])
            pi, pa = ti, ta
        for mode, lag in zip(MODES, (0, pi//4, -(pa//4))):
            ref = frozen[case, mode, "dual"]
            hold = 0
            if native:
                # The archived final pass records total read/write traffic and its K subset.
                il, idr = float(ref["k_lr"]), float(ref["k_dr"])
                al = float(ref["lr"]) + float(ref["lw"]) - il
                adr = float(ref["dr"]) + float(ref["dw"]) - idr
                shared = r["policy"] == "shared"
                if shared and lag < 0:
                    intervals = edges[f'{r["profile"]}-{r["length"]}-300000-cold8']
                    for left, right in intervals:
                        if left <= -lag/ta < right:
                            hold = max(0, round(ta*right) + lag)
                            break
                check(int(ref["wait_ns"]) == hold and float(ref["reference_A"]) == reduced, case)
            else:
                il, al = float(r["ibytes"]), float(r["abytes"])
                idr = il/int(r["fan"])
                adr = al*int(r["unique"])/16 if pressure else float(r["adr"])
            di, da = max(ti, il/l2, idr/dram), max(ta, al/l2, adr/dram)
            duty = min(1., da/reduced) if native and shared else 1.
            if native:
                x, y, a, b = il/di/l2, idr/di/dram, al*duty/da/l2, adr*duty/da/dram
            else:
                x, y, a, b = il/l2/di, idr/dram/di, al/l2/da, adr/dram/da
            check(int(ref["lag_ns" if native else "lag"]) == lag, case)
            offer = dict(board=board, test=tag, case=case, mode=mode,
                         subset=r.get("kind", "all"), lag=lag, wait=hold, duty=duty,
                         ni=ni, na=na, x=x, y=y, a=a, b=b, ti=ti, ta=ta, di=di, da=da)
            yield offer, ref, pairs, repeats


def grants(jobs, scratch):
    program = scratch/"ports"
    subprocess.run(["make", "-C", HEADER.parent, "compare-ports", f"OUT={scratch.resolve()}"],
                   check=True)
    stream = "".join(" ".join(str(o[k]) for k in ("x", "y", "a", "b", "ni", "na"))+"\n"
                     for o, *_ in jobs)
    text = subprocess.check_output([program], input=stream, text=True)
    for line in text.splitlines():
        f, g, i, a = map(float, line.split())
        check(0 <= i <= f <= 1 and 0 <= a <= g <= 1 and i+a > 0, "invalid grants")
        yield f, g, i, a


def finish(o, f, g):
    """Compute overlap in service time and restore the event boundary."""
    g *= o["duty"]
    lag, wait = o["lag"], o["wait"]
    di, da = o["di"], o["da"]
    both = max(0., min((di-max(lag-wait, 0))/f if f else math.inf,
                       (da-max(wait-lag, 0))/g if g else math.inf))
    i, a = di+(1-f)*both+wait, da+(1-g)*both
    return i, a, max(i+max(-lag, 0), a+max(lag, 0))


def difference(pred, ref, native):
    fields = ("i_ns", "a_ns", "elapsed_ns") if native else ("i_pred_ns", "a_pred_ns", "wall_pred_ns")
    error = max(abs(x-float(ref[k])) for x, k in zip(pred, fields))
    check(error <= 1e-5, (ref["case"], ref["mode"], ref["variant"], error))
    return error


def replay(data, scratch):
    jobs = [row for board in ("5080", "5090") for tag in SIZE for row in inputs(data, board, tag)]
    rows = []
    for job, (f, g, i, a) in zip(jobs, grants(jobs, scratch), strict=True):
        o, dual, _, _ = job
        native = o["test"] == "native"
        pred = finish(o, i, a)
        delta = difference(pred, dual, native)
        rows.append(dict(**o, hard_i=f, hard_a=g, ports_i=i, ports_a=a,
                         dual_delta_ns=delta, i_pred=pred[0],
                         a_pred=pred[1], wall_pred=pred[2]))
    # Compare to frozen outputs only after issuing every prediction.
    original = data.model.parent/"20261224-v11-integration/device-final/conditions.csv"
    sha = digest(original)
    check(sha == "e0bd1eb2d2c267f904212ff17790e1f90d4c7646f95a558c4fe947cf4b9acb55", original)
    data.used[original] = sha
    with original.open() as stream:
        for row, ref in zip(rows, csv.DictReader(stream), strict=True):
            for field in ("board", "test", "case", "mode"):
                check(row[field] == ref[field], (field, row["case"]))
            for field in ("hard_i", "hard_a", "ports_i", "ports_a"):
                check(math.isclose(row[field], float(ref[field]), rel_tol=1e-12, abs_tol=1e-14),
                      (field, row["case"]))

    events = {}
    for (_, _, path, n), r in zip(jobs, rows):
        if path not in events:
            events[path] = durations(data.csv(path), MODES, n)
        i, a, wall, lag = events[path][r["case"], r["mode"]]
        check(lag == r["lag"] and min(i, a, wall) > 0, "paired release or duration")
        r.update(i_ns=i, a_ns=a, wall_ns=wall)
    return rows


def scores(data, rows):
    groups = defaultdict(list)
    for r in rows:
        for subset in {"all", r["subset"]}:
            groups[r["board"], r["test"], subset].append(r)
    expected = {(r["device"], r["test"], r["subset"], r["arm"]): r
                for r in data.csv(data.model/"analysis/scores.csv")
                if r["variant"] == "dual" and r["placement"] == "pooled" and r["panel"] == "all"}
    for key, group in sorted(groups.items()):
        for arm in ARMS:
            ref = expected[key+(arm,)]
            check(len(group) == int(ref["n"]), key)
            errors = [r[arm+"_pred"]-r[arm+"_ns"] for r in group]
            pct = [100*d/r[arm+"_ns"] for d, r in zip(errors, group)]
            solo = [r["ti"] if arm == "i" else r["ta"] if arm == "a" else
                    max(r["ti"]+max(0, -r["lag"]), r["ta"]+max(0, r["lag"])) for r in group]
            stats = dict(mape=mean(map(abs, pct)), signed=mean(pct),
                         p95=sorted(map(abs, pct))[math.ceil(.95*len(group))-1],
                         maximum=max(map(abs, pct)), above15=sum(abs(v) > 15 for v in pct),
                         mae_pp=100*mean(abs(d)/t for d, t in zip(errors, solo)))
            check(all(abs(v-float(ref[k])) < 1e-8 for k, v in stats.items()), (key, arm, stats))
            yield dict(board=key[0], test=key[1], subset=key[2], arm=arm, n=len(group),
                       **stats, under=sum(d < 0 for d in errors),
                       bias_pp=100*mean(d/t for d, t in zip(errors, solo)),
                       archived_mape=ref["mape"], max_delta_ns=max(r["dual_delta_ns"] for r in group))


def write(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = Evidence(args.archive)
    check(HEADER.is_file(), "Run from the model repository root")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        rows = replay(data, Path(tmp))
    summary = list(scores(data, rows))
    args.output.mkdir()
    write(args.output/"conditions.csv", rows)
    write(args.output/"scores.csv", summary)
    paths = sorted([Path(__file__).resolve().relative_to(Path.cwd()),
                    Path("sm120/model/tests/compare_ports.cpp"), HEADER, Path("sm120/model/runtime/grid.hpp"),
                    Path("sm120/model/runtime/prefill.hpp")])
    with (args.output/"inputs.sha256").open("x") as out:
        for path in paths:
            print(digest(path), path, sep="  ", file=out)
        for path, sha in sorted(data.used.items()):
            print(sha, path.relative_to(data.root), sep="  ", file=out)
    print(len(rows), "verified grant pairs,", len(summary), "verified score rows")
    print("Largest timing difference in ns", max(r["dual_delta_ns"] for r in rows))


if __name__ == "__main__":
    main()
