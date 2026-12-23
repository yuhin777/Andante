"""Generate an exploratory launcher from the exact frozen source in a scratch directory."""
import hashlib
from pathlib import Path

def source(name, expected):
    p = Path(name)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
    return p.read_text()

cu=source('proxy.cu','82f924b212b80582946f0109f800c8c95c5f680cbb25cc8f5ae834ec43668b2a')
cu=cu.replace('extern "C" int reader', '''static int reserve_bytes = 0;
extern "C" int configure(int reserve) {
  if (cudaFuncSetAttribute(scan,cudaFuncAttributeMaxDynamicSharedMemorySize,65536)!=cudaSuccess)
    return -1;
  reserve_bytes=reserve;
  int blocks;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,scan,512,reserve)!=cudaSuccess)
    return -2;
  return blocks;
}
extern "C" void reservation(int bytes) { reserve_bytes=bytes; }
extern "C" int reader''').replace('scan<<<8,512,0,stream>>>','scan<<<8,512,reserve_bytes,stream>>>')
Path("placed.cu").write_text(cu)
p=source("measure.py","28730119038319d7eae640f4805b9bb7126d203b011a8c99fb212903d3dab653")
p=p.replace('primary = cuda.Stream()', '''require(board=="5090" and phase=="time" and cohort=="test","diagnostic only")
occupancy = [lib.configure(x) for x in (0,65536)]
print("max scan blocks per SM",occupancy)
require(occupancy[0]>1 and occupancy[1]==1,"placement")
lib.reservation.restype=None
lib.reservation(0)
primary = cuda.Stream()''')
p=p.replace('"k_window_ns","k_median_ns")','"k_window_ns","k_median_ns","reserved")')
p=p.replace('rep, pi=0, pa=0):','rep, pi=0, pa=0, reserve=0):\n        lib.reservation(reserve)')
p=p.replace('pct={"plus":','pct={"mathMinus":-70, "plus":')
p=p.replace('pi if mode=="mathI" else 0','pi if mode in ("mathI","mathMinus") else 0')
p=p.replace('if mode!="mathI":','if mode not in ("mathI","mathMinus"):')
p=p.replace('sms,k_window,k_med),strict=True','sms,k_window,k_med,reserve),strict=True')
p=p[:p.index('        scenarios=')]+'''        setup="warm_pair"
        pi,pa=[int(median(self.launch(setup,m,j) for j in range(-5,0))) for m in ("I","A")]
        timers[self.key+"/"+setup]=[pi,pa]
        modes=[(m,b) for b in (0,65536) for m in ("I","A","joint","mathI","minus","mathMinus")]
        for rep in range(21):
            rng.shuffle(modes)
            for mode,reserve in modes:
                self.launch(setup,mode,rep,pi,pa,reserve)
        self.verify()
        print(self.key,setup,pi,pa,flush=True)


'''+p[p.index('for key in design:'):]
Path("placement.py").write_text(p)
