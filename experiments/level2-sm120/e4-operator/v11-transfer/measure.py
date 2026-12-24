"""Eager native consumer and controlled reader without a profiler."""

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


from design import BUNDLE, SOLOS, check, geometry, groups, rows, write
from freeze import doc
from importlib.metadata import version
from consumer import fixture

sys.path.insert(0, str(Path("bundle").resolve()))
import prepared
import torch
import capture
from batch import digest
from reference import metadata

dest=Path(sys.argv[1])
cfg=doc(dest/"config.json")
phase=cfg["phase"]
reps=cfg["reps"]
solo=Path(cfg["solo"]) if phase=="joint" else None
out=dest/"time"
out.mkdir()
check(__debug__ and prepared.suite.validate(Path("bundle")) == BUNDLE, "Wrong bundle")
capture.sources()
cuda = torch.cuda
torch.backends.cuda.matmul.allow_tf32 = False
meta = metadata()
sms=meta["sms"]
check(cuda.device_count()==1 and sms in (84,170),"One supported SM120 GPU required")
check(meta["gpu"]=={84:"NVIDIA GeForce RTX 5080",170:"NVIDIA GeForce RTX 5090"}[sms],
      "Unexpected GPU model")
check(not cfg["expect_sms"] or sms==cfg["expect_sms"],"Unexpected SM count")
check(reps==21 or sms==84,"Reduced repetition count applies only to the rehearsal")
meta["versions"]={name:version(name) for name in ("flashinfer-python","torch","triton","numpy",
                                                  "nvidia-ml-py")}
check(meta["torch"]=="2.11.0+cu130" and meta["triton"]=="3.6.0" and
      meta["python"].startswith("3.12."),"Unexpected runtime version")
probe=ct.CDLL(str(dest/"probe.so"))
green_error="disabled explicitly" if cfg["shared_only"] else ""
green=None
if not green_error:
    try:
        green=ct.CDLL(str(dest/"green.so"))
    except OSError as e:
        green_error=str(e)
readers={n:ct.CDLL(str(dest/f"reader{n}.so")) for n in (8,64)}
meta["resources"] = {}
for n,lib in readers.items():
    resources = (ct.c_int*4)()
    check(lib.resources(resources) == 0, "Resource query failed")
    meta["resources"][str(n)] = dict(registers=resources[0], shared=resources[1], local=resources[2],
                                resident=resources[3])
meta.update(torch_version=torch.__version__, bundle=BUNDLE)
meta["reps"]=reps
if solo:
    check(meta==doc(solo/"device.json"),"Runtime or GPU changed")
(dest / "device.json").write_text(json.dumps(meta, indent=2))


def call(fn, stream, *args):
    def arg(x):
        return ct.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else x
    code = fn(ct.c_void_p(stream.cuda_stream), *(arg(x) for x in args))
    check(code == 0, f"CUDA launch failed with code {code}")


def streams(n):
    check(green is not None,green_error)
    pair,counts=(ct.c_void_p*4)(),(ct.c_int*2)()
    rc=green.create_pair(n,pair,counts)
    check(rc==0,f"Green context API error {rc}")
    if list(counts)!=[n,sms-n]:
        green.drop_pair(pair)
        raise ValueError(f"Requested {n}+{sms-n}, received {list(counts)}")
    return pair,cuda.ExternalStream(pair[0]),cuda.ExternalStream(pair[2])


def coverage(first,second,sizes,path):
    trace=[torch.empty((2*sms,4),device="cuda",dtype=torch.int64) for _ in range(2)]
    cuda.synchronize()
    observed,zones=[],[set(),set()]
    for _ in range(3):
        for stream,buf in zip((first,second),trace):
            call(probe.probe,stream,buf,len(buf),120000)
            stream.synchronize()
        pair=[buf.cpu().tolist() for buf in trace]
        observed.append(pair)
        for group,raw in zip(zones,pair):
            group.update(row[0] for row in raw)
    path.write_text(json.dumps(dict(samples=observed,zones=[sorted(v) for v in zones])))
    check([len(v) for v in zones]==sizes and len(zones[0]|zones[1])==sms,
          f"Requested {sizes}, observed {[len(v) for v in zones]}")
    return zones[0]


availability={}
for n in (8,64):
    pair=None
    try:
        pair,x,y=streams(n)
        coverage(x,y,[n,sms-n],out/f"preflight-{n}.json")
        availability[str(n)]=dict(available=True,sizes=[n,sms-n])
        del x,y
    except (RuntimeError,ValueError) as e:
        availability[str(n)]=dict(available=False,reason=str(e))
    finally:
        if pair:
            check(green.drop_pair(pair)==0,"Green preflight teardown")
print("Placement",availability,flush=True)
(dest/"availability.json").write_text(json.dumps(availability,indent=2))
if solo:
    frozen=doc(solo/"availability.json")
    check(all(not v["available"] or availability[k]["available"] for k,v in frozen.items()),
          "Registered partition unavailable")
    availability=frozen
plan=list(rows(sms,[int(n) for n,v in availability.items() if v["available"]]))
write(dest/"design.csv",plan)
if solo:
    check((dest/"design.csv").read_bytes()==(solo/"design.csv").read_bytes(),"Panel changed")
cases=defaultdict(lambda:defaultdict(list))
for r in plan:
    cases[r["key"]][r["case"]].append(r)
sources=doc(Path("sources.json"))


data = (out / "events.csv").open("x", newline="")
sink = csv.writer(data)
sink.writerow("case mode rep lag_ns order i0 i1 a0 a1 k_start k_last k_end launch_span_ns max_slip_ns mean_slip_ns late_fraction i_digest sm_ids i_clock_mhz".split())
rng = random.Random(902521)
pilots = doc(solo/"pilots.json") if solo else {}
sweep = cuda.Stream()
flush_data = torch.empty(384<<20, device="cuda", dtype=torch.uint8).random_()
events = [cuda.Event(enable_timing=True) for _ in range(5)]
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
        for tensor in self.op.results[1:]:
            tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
        if self.name == "csa":
            self.op.case.counts.zero_()
            self.op.case.lens.zero_()
        self.attend()
        self.verify()
        local, ratio, period, stride = geometry(self.name, self.length)
        self.spec = (local, ratio, period)
        self.halves = 2 * sum(groups(self.name, self.length))
        self.keys = torch.empty(stride*(128//min(v[0]["fan"] for v in cases[key].values())),
                                device="cuda", dtype=torch.uint8).random_(
                                    generator=torch.Generator(device="cuda").manual_seed(17717))
        self.epoch = torch.empty(1, device="cuda", dtype=torch.int64)
        self.trace = torch.empty((128, 9), device="cuda", dtype=torch.int64)
        self.checks = {}
        for _ in range(10):
            self.attend()
        cuda.synchronize()

    def attend(self):
        self.op.mapping()
        self.op.attention()

    def verify(self):
        check(digest(*self.op.results) == self.identity["results_sha256"], "Native outputs changed")
        check(digest(*self.op.inputs) == self.identity["dense_sha256"], "Dense inputs changed")

    def launch(self, point, rep, pi=0, pa=0):
        global order
        start, i0, i1, a0, a1 = events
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
                self.attend()
            a1.record(peer)

        call(lib.flush, sweep, flush_data)
        sweep.synchronize()
        label = point["mode"]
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
        peer.synchronize()
        primary.synchronize()

        def ns(event):
            return round(start.elapsed_time(event)*1e6)

        t0, t1 = (ns(i0), ns(i1)) if run_i else (0, 0)
        u0, u1 = (ns(a0), ns(a1)) if run_a else (0, 0)
        first = last = finish = span = peak = slip = late = 0
        checksum = sms = ""
        mhz = 0
        if run_i:
            epoch = self.epoch.item()
            raw = self.trace.cpu().tolist()
            first, last, finish = (min(x[0] for x in raw)-epoch, max(x[1] for x in raw)-epoch,
                                   max(x[2] for x in raw)-epoch)
            span = max(x[0] for x in raw) - min(x[0] for x in raw)
            check(all(epoch < x[0] <= x[1] <= x[2] for x in raw), "Invalid issue trace")
            w = point["warps"]
            mhz = median(x[8]*1000/(x[2]-x[0]) for x in raw)
            check(all(x[3] in self.eligible for x in raw), "Reader escaped SM partition")
            check(all(x[3] == raw[t//w*w][3] for t, x in enumerate(raw)), "Mismatched CTA")
            sms = " ".join(str(x[3]) for x in raw[::w])
            if not control:
                peak = max(x[6] for x in raw)
                slip, late = (sum(x[k] for x in raw)/self.halves for k in (5, 7))
                checksum = hashlib.sha256(str([x[4] for x in raw]).encode()).hexdigest()
                check(self.checks.setdefault(fan, checksum) == checksum, "K scan checksum mismatch")
            if rep == 0:
                path = out / (point["case"]+"-"+label+".json")
                path.write_text(json.dumps(dict(epoch=epoch, warps=raw)))
        check((not run_i or t1 > t0) and (not run_a or u1 > u0), "Missing elapsed time")
        check((mode != "IA" or t1 <= u0) and (mode != "AI" or u1 <= t0), "Serial overlap")
        sink.writerow((point["case"], label, rep, lag, order, t0, t1, u0, u1,
                       first, last, finish, span, peak, slip, late, checksum, sms, mhz))
        order += 1
        return max(t1,u1)-(min(t0,u0) if run_i and run_a else max(t0,u0))

    def run(self):
        global primary, peer, lib
        conditions = list(cases[self.key].items())
        rng.shuffle(conditions)
        for name, points in conditions:
            p = points[0]
            n = p["n_i"]
            lib = readers[n]
            if p["policy"] == "green":
                pair,primary,peer=streams(n)
            else:
                primary,peer = cuda.Stream(),cuda.Stream()
            self.eligible=coverage(primary,peer,[p["i_capacity"],p["n_a"]],out/(name+"-zones.json"))
            with cuda.stream(peer):
                for _ in range(5):
                    self.attend()
            peer.synchronize()
            self.verify()
            if phase=="solo":
                pilots[name]=[int(median(self.launch(v,r) for r in range(-5,0))) for v in points[:2]]
            pi,pa=pilots[name]
            selected=[r for r in points if (r["mode"] in SOLOS)==(phase=="solo")]
            for rep in range(reps):
                sample=list(selected)
                rng.shuffle(sample)
                for v in sample:
                    self.launch(v,rep,pi,pa)
            data.flush()
            self.verify()
            print(phase,name,pi,pa,flush=True)
            if p["policy"]=="green":
                del primary,peer
                check(green.drop_pair(pair)==0, "Green context teardown")


for key in cases:
    print("Creating", key, flush=True)
    case = Case(key)
    case.run()
    (out / (sources[key]["file"]+".json")).write_text(json.dumps(case.identity, indent=2))
    if solo:
        check(case.identity==doc(solo/"time"/(sources[key]["file"]+".json")),"Fixture changed")
    del case
    gc.collect()
    cuda.empty_cache()
data.close()
(dest/"pilots.json").write_text(json.dumps(pilots,indent=2))
if phase=="solo":
    from reduce import solo_table
    write(dest/"solos.csv",solo_table(dest,plan))
