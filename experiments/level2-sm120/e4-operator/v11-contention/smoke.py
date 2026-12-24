import ctypes as c
import json
from pathlib import Path
import torch
cuda=torch.cuda
cuda.init()
assert cuda.get_device_properties(0).multi_processor_count==84
lib=c.CDLL(str(Path("green.so").resolve()))
def launch(s,x,t=1000000):
    assert lib.probe(c.c_void_p(s.cuda_stream),c.c_void_p(x.data_ptr()),len(x),t)==0
for n in (8,64):
    pair=(c.c_void_p*4)()
    counts=(c.c_int*2)()
    rc=lib.create_pair(n,pair,counts)
    print(n,rc,list(counts),flush=True)
    if rc:
        continue
    i,a=[cuda.ExternalStream(s) for s in pair[::2]]
    x,y=[torch.zeros((m,4),device="cuda",dtype=torch.long) for m in counts]
    cuda.synchronize()
    for capture in (False,True):
        if capture:
            graph=cuda.CUDAGraph()
            with cuda.graph(graph):
                launch(torch.cuda.current_stream(),y)
        launch(i,x)
        with cuda.stream(a):
            if capture:
                graph.replay()
            else:
                launch(a,y)
        cuda.synchronize()
        u,v=x.tolist(),y.tolist()
        one,two=({r[0] for r in t} for t in (u,v))
        print(n,capture,len(one),len(two),len(one&two),min(z[2] for z in u+v)-max(z[1] for z in u+v),flush=True)
        Path(f"out/{n}-{int(capture)}.json").write_text(json.dumps(dict(i=u,a=v)))
    del graph,i,a
    assert lib.drop_pair(pair)==0
