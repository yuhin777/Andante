"""Measure a native Mapping + Attention graph and a controlled scanner."""

from collections import defaultdict
import csv
import ctypes as ct
import gc
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

from design import BUNDLE, GPU, check, geometry, groups, rows
from consumer import fixture

sys.path.insert(0, str(Path("bundle").resolve()))
import prepared
import torch
import capture
from batch import digest
from reference import metadata

panel, phase = sys.argv[1:]
profile = phase == "counter"
out = Path("out") / phase / str(time.time_ns())
out.mkdir(parents=True)
check(__debug__ and prepared.suite.validate(Path("bundle")) == BUNDLE, "Wrong bundle")
capture.sources()
cuda = torch.cuda
torch.backends.cuda.matmul.allow_tf32 = False
meta = metadata()
check(meta["uuid"] == GPU and meta["sms"] == 84 and cuda.device_count() == 1, "Wrong board")
plan = list(rows(panel))
with Path("design.csv").open() as f:
    check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in plan], "Wrong plan")
cases = defaultdict(lambda:defaultdict(list))
for r in plan:
    cases[r["key"]][r["case"]].append(r)
sources = json.loads(Path("sources.json").read_bytes())
lib = ct.CDLL(str(Path("proxy.so").resolve()))
resources = (ct.c_int*4)()
check(lib.resources(resources) == 0, "Resource query failed")
meta.update(registers=resources[0], shared=resources[1], local=resources[2],
            resident=resources[3], torch_version=torch.__version__, bundle=BUNDLE)
(out / "device.json").write_text(json.dumps(meta, indent=2))


def call(fn, stream, *args):
    def arg(x):
        return ct.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else x
    code = fn(ct.c_void_p(stream.cuda_stream), *(arg(x) for x in args))
    check(code == 0, f"CUDA launch failed with code {code}")


data = (out / "events.csv").open("x", newline="")
sink = csv.writer(data)
sink.writerow("case mode rep lag_ns order i0 i1 a0 a1 k_start k_last k_end launch_span_ns max_slip_ns mean_slip_ns late_fraction i_digest sm_ids condition_ns".split())
activity = (out / "activity.jsonl").open("x")
rng = random.Random(8372 if profile else 2833)
pilots = {} if not profile else json.loads(Path("out/pilots.json").read_bytes())
peer, primary = cuda.Stream(), cuda.Stream()
runtime = cuda.cudart()
flush_data = torch.empty(384<<20, device="cuda", dtype=torch.uint8).random_()
events = [cuda.Event(enable_timing=True) for _ in range(7)]
for event in events:
    event.record()
cuda.synchronize()
order = 0


class Case:
    def __init__(self, key):
        self.key = key
        offset, length, self.name = key.split("/")
        self.length = int(length)
        self.op, self.identity = fixture(torch, self.name, self.length, int(offset), sources[key])
        self.graph, _ = capture.graph_for(torch, [self.op.mapping, self.op.attention], False, False)
        for tensor in self.op.results[1:]:
            tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
        if self.name == "csa":
            self.op.case.counts.zero_()
            self.op.case.lens.zero_()
        self.graph.replay()
        self.verify()
        local, ratio, period, stride = geometry(self.name, self.length)
        self.spec = (local, ratio, period)
        self.halves = 2 * sum(groups(self.name, self.length))
        self.keys = torch.empty(stride*(128//min(v[0]["fan"] for v in cases[key].values())),
                                device="cuda", dtype=torch.uint8).random_(
                                    generator=torch.Generator(device="cuda").manual_seed(17717))
        self.epoch = torch.empty(1, device="cuda", dtype=torch.int64)
        self.trace = torch.empty((128, 8), device="cuda", dtype=torch.int64)
        self.checks = {}
        for _ in range(10):
            self.graph.replay()
        cuda.synchronize()

    def verify(self):
        check(digest(*self.op.results) == self.identity["results_sha256"], "Graph outputs changed")
        check(digest(*self.op.inputs) == self.identity["dense_sha256"], "Dense inputs changed")

    def launch(self, point, rep, pi=0, pa=0, tracing=False, condition=""):
        global order
        start, i0, i1, a0, a1, c0, c1 = events
        control = point["mode"].startswith("control_")
        mode = point["mode"].removeprefix("control_")
        run_i, run_a = mode != "A", mode != "I"
        fan, pct = point["fan"], point["lag_pct"]
        lag = (pi*pct//100) if pct >= 0 else -(pa*(-pct)//100)

        def index():
            i0.record(primary)
            call(lib.reader, primary, self.keys, self.length, fan, *self.spec, pi if control else 0,
                 self.trace)
            i1.record(primary)

        def main():
            a0.record(peer)
            with cuda.stream(peer):
                self.graph.replay()
            a1.record(peer)

        call(lib.flush, primary, flush_data)
        condition_ns = 0
        label = point["mode"]
        if condition:
            def prime(arm):
                if arm == "I":
                    call(lib.reader, primary, self.keys, self.length, fan, *self.spec, 0, self.trace)
                else:
                    with cuda.stream(primary):
                        self.graph.replay()
            label = f"evict_{mode}_{condition}"
            prime(mode)
            c0.record(primary)
            if condition == "other":
                prime("A" if mode == "I" else "I")
            else:
                call(lib.delay, primary, pa if mode == "I" else pi)
            c1.record(primary)
            c1.synchronize()
            condition_ns = round(c0.elapsed_time(c1)*1e6)
        elif point["state"] == "warm":
            with cuda.stream(primary):
                self.graph.replay()
        cuda.synchronize()
        if profile:
            runtime.cudaProfilerStart()
        call(lib.mark, primary, self.epoch)
        start.record(primary)
        peer.wait_event(start)
        if mode == "AI" or lag < 0:
            if lag < 0:
                call(lib.delay, primary, -lag)
            main()
            if mode == "AI":
                primary.wait_event(a1)
            index()
        else:
            if run_i:
                index()
            if mode == "IA":
                peer.wait_event(i1)
            if lag > 0:
                call(lib.delay, peer, lag)
            if run_a:
                main()
        cuda.synchronize()
        if profile:
            runtime.cudaProfilerStop()

        def ns(event):
            return round(start.elapsed_time(event)*1e6)

        t0, t1 = (ns(i0), ns(i1)) if run_i else (0, 0)
        u0, u1 = (ns(a0), ns(a1)) if run_a else (0, 0)
        if tracing:
            return
        first = last = finish = span = peak = slip = late = 0
        checksum = sms = ""
        if run_i:
            epoch = self.epoch.item()
            raw = self.trace.cpu().tolist()
            first, last, finish = (min(x[0] for x in raw)-epoch, max(x[1] for x in raw)-epoch,
                                   max(x[2] for x in raw)-epoch)
            span = max(x[0] for x in raw) - min(x[0] for x in raw)
            check(all(epoch < x[0] <= x[1] <= x[2] for x in raw), "Invalid issue trace")
            check(all(x[3] == raw[t//16*16][3] for t, x in enumerate(raw)), "Mismatched CTA")
            sms = " ".join(str(x[3]) for x in raw[::16])
            if not control:
                peak = max(x[6] for x in raw)
                slip, late = (sum(x[k] for x in raw)/self.halves for k in (5, 7))
                checksum = hashlib.sha256(str([x[4] for x in raw]).encode()).hexdigest()
                check(self.checks.setdefault(fan, checksum) == checksum, "K scan checksum mismatch")
                if rep == 0 and not condition:
                    path = out / (point["case"]+"-"+mode+".json")
                    path.write_text(json.dumps(dict(epoch=epoch, warps=raw)))
        check((not run_i or t1 > t0) and (not run_a or u1 > u0), "Missing elapsed time")
        check((mode != "IA" or t1 <= u0) and (mode != "AI" or u1 <= t0), "Serial overlap")
        sink.writerow((point["case"], label, rep, lag, order, t0, t1, u0, u1,
                       first, last, finish, span, peak, slip, late, checksum, sms, condition_ns))
        order += 1
        return max(t1,u1)-(min(t0,u0) if run_i and run_a else max(t0,u0))

    def run(self):
        for name, points in cases[self.key].items():
            if not profile:
                pilots[name] = [int(median(self.launch(p, r) for r in range(-5,0)))
                                for p in points[:2]]
            pi, pa = pilots[name]
            reps = (1 if profile else 2) if panel == "smoke" else (2 if profile else 11)
            for rep in range(reps):
                sample = list(points)
                rng.shuffle(sample)
                for p in sample:
                    self.launch(p, rep, pi, pa)
            if points[0]["deep"] and points[0]["state"] == "cold":
                direction = [(p, c) for p in points[:2] for c in ("idle", "other")]
                for rep in range(reps):
                    rng.shuffle(direction)
                    for p, treatment in direction:
                        self.launch(p, rep, pi, pa, condition=treatment)
            data.flush()
            self.verify()
            print(phase, name, pi, pa, flush=True)
            if not profile:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
                    for p in points:
                        self.launch(p, 0, pi, pa, tracing=True)
                kernels = [dict(name=x.name, stream=x.device_resource_id, begin=x.time_range.start,
                                end=x.time_range.end) for x in pr.events()
                           if str(x.device_type).endswith("CUDA")]
                print(json.dumps(dict(case=name, kernels=kernels)), file=activity, flush=True)
                self.verify()


for key in cases:
    print("Creating", key, flush=True)
    case = Case(key)
    case.run()
    (out / (sources[key]["file"]+".json")).write_text(json.dumps(case.identity, indent=2))
    del case
    gc.collect()
    cuda.empty_cache()
data.close()
activity.close()
if not profile:
    Path("out/pilots.json").write_text(json.dumps(pilots, indent=2))
    # Publish a physically separate, timing-only input before Nsight starts.
    from design import write
    samples = defaultdict(list)
    with (out / "events.csv").open() as f:
        for r in csv.DictReader(f):
            if r["mode"] in ("I", "A", "control_I") and int(r["rep"]) >= 0:
                t = int(r["a1"])-int(r["a0"])+int(r["i1"])-int(r["i0"])
                samples[r["case"], r["mode"]].append(t)
    single = []
    for p in plan:
        if p["mode"] in ("I", "A", "control_I"):
            s = samples[p["case"], p["mode"]]
            check(len(s) == (2 if panel == "smoke" else 11), "Missing lone samples")
            pi, pa = pilots[p["case"]]
            single.append(dict(**p, pilot_i_ns=pi, pilot_a_ns=pa,
                               i_ns=0 if p["mode"]=="A" else median(s),
                               a_ns=median(s) if p["mode"]=="A" else 0,
                               elapsed_ns=median(s)))
    write(Path("out/solos.csv"), single)
