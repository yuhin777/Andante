"""Prepared full-consumer co-runs. All clocks in ns, sizes in bytes."""
import csv
import ctypes as ct
import gc
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys

board, cohort, phase, source = sys.argv[1:]
out = Path("output")
sys.path.insert(0, str(Path("bundle").resolve()))
import torch
import prepared
import capture
from batch import digest
from reference import metadata
from solo_counters import install_addresses, traffic

cuda = torch.cuda
torch.backends.cuda.matmul.allow_tf32 = False
def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# Load the same SM120 ahead-of-time image on both hosts. Preserve FlashInfer's
# original TVM-FFI post-load adapter. Unknown JIT requests fail closed.
def pinned(self):
    require(self.name in ("sm120_dsa_indexer", "sparse_mla_sm120"), self.name)
    binary = libroot / self.name / (self.name + ".so")
    require(sha(binary) == pins[self.name], "changed cached kernel")
    return self.load(binary)


from flashinfer.jit.core import JitSpecNvcc
libroot = Path(source)
pins = json.loads(Path("images.json").read_text())
JitSpecNvcc.build_and_load = pinned
manifest = prepared.suite.validate(Path("bundle"))
capture.sources()
meta = metadata()
require(meta["sms"] == int({"5080":84,"5090":170}[board]), "board")
meta.update(torch=torch.__version__, torch_cuda=torch.version.cuda, bundle=manifest, images=pins)
(out/(phase+"-device.json")).write_text(json.dumps(meta, indent=2))
pilot = cohort == "pilot"
profile = phase == "counter"
reps = 2 if profile else 5 if pilot else 21
design = json.loads(Path("design.json").read_text())[cohort]
refs = json.loads(Path("reference.json").read_text())
tiles = json.loads(Path("tiles.json").read_text())
seeds = dict(time=3401, repeat=9919, counter=3787, trace=3703)
rng = random.Random(seeds[phase])
if not profile:
    rng.shuffle(design)
calibration = out/"pilots.json"
timers = json.loads(calibration.read_text()) if profile or phase=="trace" else {}
lib = ct.CDLL(str(Path("proxy.so").resolve()))
def call(fn, stream, *args):
    def arg(x):
        return ct.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else x
    err=fn(ct.c_void_p(stream.cuda_stream), *(arg(x) for x in args))
    require(not err, f"cuda error {err}")


primary = cuda.Stream()
peer = cuda.Stream()
flush = torch.empty(384<<20,device="cuda",dtype=torch.uint8).random_()
trash = torch.empty(1024*256,device="cuda",dtype=torch.int32)
runtime = cuda.cudart()
records = []
data = (out/(phase+".csv")).open("w", newline="")
writer = None
schema = ("key","setup","mode","rep","lag","i0","i1","a0","a1","i_cta_ns","i_q_ns",
          "i_launch_span","i_digest","pilot_i","pilot_a","overlap_ns","elapsed","order","sm_ids","k_window_ns","k_median_ns")
writer = csv.DictWriter(data,schema,lineterminator="\n")
writer.writeheader()
counter=0


class Case:
    def __init__(self, key):
        offset, length, name = key.split("/")
        ref = refs[key]
        require(manifest == ref["bundle"],"bundle")
        op = self.op = prepared.make_request(torch, name, int(length),
                    (713 if name=="csa" else 20261210) + int(offset))
        if name=="csa":
            op.record["validation"]["backend"]=prepared.benchmark.kernels.BACKENDS["csa"]
        install_addresses(torch, op, digest, ref["request"], Path("addresses")/key/"first.i32")
        self.graph,_=capture.graph_for(torch,[op.mapping,op.attention],False,False)
        for x in op.results[1:]:
            x.fill_(float("nan") if x.is_floating_point() else -2)
        if hasattr(op,"case"):
            op.case.counts.zero_()
            op.case.lens.zero_()
        self.graph.replay()
        self.verify()
        for _ in range(5):
            self.graph.replay()
        cuda.synchronize()
        self.key = key
        self.query = 18432 if name in ("glm","kimi","mistral") else 36864
        self.qtime = 4297 if self.query==18432 else 7741
        self.words = op.ids.numel()//128
        spec=[]
        for body,retire,total in tiles[key]:
            n=total-self.query
            require(n>0 and n%1088==0 and retire>=self.words*2+852, "geometry")
            spec.append([n//16,round((body-self.qtime-118)*1000/2730),
                         round((retire-852-2*self.words)*1000/2730),0])
        self.spec = torch.tensor(spec,dtype=torch.int32,device="cuda")
        self.stride = max(x[0] for x in spec)
        gen=torch.Generator(device="cuda").manual_seed(517)
        def live(n):
            return torch.empty(n,device="cuda",dtype=torch.uint8).random_(generator=gen)
        self.q=live(self.query*128)
        self.k=live(64*self.stride*16)
        self.ids=torch.empty(128*self.words,device="cuda",dtype=torch.int32)
        self.trace=torch.empty((128,6),device="cuda",dtype=torch.int64)
        self.hashes={}
        records.append(dict(key=key,request=op.record,logical=traffic(name),reference=ref["raw_sha256"],
                     q_bytes=self.query*128,k_bytes=sum(x[0]*16 for x in spec),id_write=4*self.words*128,
                     scan_template_ns=max(t[0]+t[1] for t in tiles[key])*1000/2730))
        self.events=[cuda.Event(enable_timing=True) for _ in range(5)]
        for e in self.events:
            e.record()
        cuda.synchronize()

    def verify(self):
        op=self.op
        require(digest(*op.results)==op.record["results_sha256"], "output, ID or map mismatch")
        require(digest(*op.inputs)==op.record["inputs_sha256"], "input mismatch")

    def launch(self, setup, mode, rep, pi=0, pa=0):
        global counter
        warm=setup!="cold_pair"
        pair=setup!="warm_common"
        run_i=mode not in ("A","empty")
        run_a=mode not in ("I","empty")
        pct={"plus":30 if cohort=="test" else 50,"minus":-70 if cohort=="test" else -50}.get(mode,0)
        lag=round((pi if pct>0 else pa)*pct/100)
        start,i0,i1,a0,a1=self.events
        def index():
            i0.record(primary)
            call(lib.reader,primary,self.q,self.k,self.stride,int(pair),self.query//16,self.words,
                 round(self.qtime*1000/2730),self.spec,self.ids,self.trace,pi if mode=="mathI" else 0)
            i1.record(primary)
        def main():
            a0.record(peer)
            if mode=="mathA":
                call(lib.reader,peer,self.q,self.k,self.stride,int(pair),self.query//16,self.words,
                     round(self.qtime*1000/2730),self.spec,self.ids,self.peer_trace,pa)
            else:
                with cuda.stream(peer):
                    self.graph.replay()
            a1.record(peer)
        call(lib.touch,primary,flush,flush.numel()//16,trash)
        if warm:
            with cuda.stream(primary):
                self.graph.replay()
        cuda.synchronize()
        if profile:
            runtime.cudaProfilerStart()
        # Enqueue both streams before a common epoch. The gate has no data payload.
        call(lib.gate,primary,ct.c_uint64(600000))
        start.record(primary)
        peer.wait_event(start)
        if mode=="AI" or lag<0:
            if lag<0: call(lib.gate,primary,ct.c_uint64(-lag))
            main()
            if mode=="AI": primary.wait_event(a1)
            index()
        else:
            if run_i: index()
            if mode=="IA": peer.wait_event(i1)
            if lag>0: call(lib.gate,peer,ct.c_uint64(lag))
            if run_a: main()
        cuda.synchronize()
        if profile:
            runtime.cudaProfilerStop()
        def ns(event): return int(round(start.elapsed_time(event)*1e6))
        t0,t1=(ns(i0),ns(i1)) if run_i else (0,0)
        u0,u1=(ns(a0),ns(a1)) if run_a else (0,0)
        ctadur=qdur=span=0
        checksum=sms=""
        k_window=k_med=0
        if run_i:
            raw=self.trace.cpu().tolist()
            ctadur=max(t[2] for t in raw)-min(t[0] for t in raw)
            qdur=median(t[1]-t[0] for t in raw)
            span=max(t[0] for t in raw)-min(t[0] for t in raw)
            sms=" ".join(str(t[4]) for t in raw[::16])
            if mode!="mathI":
                k_window=max(t[5] for t in raw)-min(t[1] for t in raw)
                k_med=median(t[5]-t[1] for t in raw)
                require(0<k_med<=k_window<=ctadur,"scan interval")
                checksum=hashlib.sha256(str([t[3] for t in raw]).encode()).hexdigest()
                require(self.hashes.setdefault(pair,checksum)==checksum, "scanner data changed")
        if run_i: require(t1>t0 and ctadur>0, "index timing")
        if run_a: require(u1>u0,"main timing")
        ov=max(0,min(t1,u1)-max(t0,u0))
        if mode in ("IA","AI"): require(ov==0,"serial overlap")
        elapsed=max(t1,u1)-(min(t0,u0) if run_i and run_a else max(t0,u0))
        writer.writerow(dict(zip(schema,(self.key,setup,mode,rep,lag,t0,t1,u0,u1,ctadur,qdur,
                        span,checksum,pi,pa,ov,elapsed,counter,sms,k_window,k_med),strict=True)))
        data.flush()
        counter+=1
        return elapsed

    def run(self):
        self.peer_trace=torch.empty_like(self.trace)
        cuda.synchronize()
        scenarios=["warm_pair","cold_pair","warm_common"]
        if phase=="trace":
            from torch.profiler import profile as trace_activity, ProfilerActivity
            setup="warm_pair"
            pi,pa=timers[self.key+"/"+setup]
            # Separate activity capture. Keep kernel timestamps as observed, never
            # substitute them for the ordinary shuffled timing population.
            modes=["joint","plus","minus","IA","mathI"]
            path=out/"activity.jsonl"
            try:
                with trace_activity(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as pr:
                    for m in modes:
                        self.launch(setup,m,0,pi,pa)
                kernels=[dict(name=x.name,stream=x.device_resource_id,begin=x.time_range.start,
                              end=x.time_range.end) for x in pr.events() if str(x.device_type).endswith("CUDA")]
                item=dict(key=self.key,modes=modes,kernels=kernels)
            except (RuntimeError,AttributeError,AssertionError) as exc:
                item=dict(key=self.key,unavailable=str(exc))
            with path.open("a") as f:
                print(json.dumps(item),file=f)
            self.verify()
            return
        if profile:
            # Following CPU preparation, the first ranges in pilot profiles can
            # run far below steady state. Warm up outside every measured range.
            # The following launch still resets the cache for each arm.
            for _ in range(64):
                self.graph.replay()
            for _ in range(512):
                call(lib.touch,primary,flush,flush.numel()//16,trash)
            cuda.synchronize()
        for setup in scenarios:
            tag=self.key+"/"+setup
            if not profile:
                timers[tag]=[int(median(self.launch(setup,m,j) for j in range(-5,0))) for m in ("I","A")]
            pi,pa=timers[tag]
            modes=["I","A","IA","AI","joint","plus","minus","mathI","mathA","empty"]
            for rep in range(reps):
                rng.shuffle(modes)
                for mode in modes:
                    self.launch(setup,mode,rep,pi,pa)
            self.verify()
            print(self.key,setup,pi,pa,flush=True)


for key in design:
    print("start",key,flush=True)
    test=Case(key)
    test.run()
    (out/(phase+"-verified.json")).write_text(json.dumps(records,indent=2))
    if phase=="time": calibration.write_text(json.dumps(timers,indent=2))
    del test
    gc.collect()
    cuda.empty_cache()
data.close()
