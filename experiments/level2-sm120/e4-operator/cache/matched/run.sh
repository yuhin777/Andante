#!/bin/bash
set -euo pipefail
mkdir output
if [[ "$1" = 5080 ]];then
  addr=$HOME/.local/share/remote-rtx5080/runs/andante-main-proxy-1221-of4a/work/addresses
else
  addr=/data/andante-cache-1222/addresses
fi
python3 - "$addr" <<'PY'
from pathlib import Path
import csv,sys,hashlib,array
with open("ids.bin","wb") as f,open("cases.txt","w") as cases:
    for r in csv.DictReader(open("origins.csv")):
        if r["length"]!="131072": continue
        b=(Path(sys.argv[1])/"400000"/"131072"/r["profile"]/"first.i32").read_bytes()
        assert hashlib.sha256(b).hexdigest()==r["sha256"]
        for kind in ("original","folded"):
            if kind=="folded":
                b=array.array("I",(x%65536 for x in array.array("I",b))).tobytes()
            f.write(b)
            print(r["profile"]+"_"+kind,"42 P 0 2 C 0 1 21 1 0 50 -50 145",r["words"],file=cases)
p=Path("pair.cu").read_text()
assert p.count("e.run(reps, controls, fractions);")==1
p=p.replace("int main(int argc", """
__global__ void displace(const uint4* p, unsigned* out) {
  unsigned sum=0;
  for(int j=blockIdx.x*threads+threadIdx.x;j<sms*slab;j+=gridDim.x*threads)
    sum+=read4(p+j);
  out[blockIdx.x*threads+threadIdx.x]=sum;
}
int main(int argc""").replace("    e.run(reps, controls, fractions);", '#include "condition.cuh"')
Path('replay.cu').write_text(p)
PY
cp *.sh *.cu *.cuh *.txt *.md *.csv output/
sha256sum *.sh *.cu *.cuh *.csv *.txt *.md ids.bin >output/inputs.sha256
nvidia-smi -q >output/before.txt
nvcc --version >output/toolkit.txt
flags=(-O3 -arch=sm_120 -std=c++17 -lineinfo -Xptxas=-v -DWINNERS)
nvcc "${flags[@]}" replay.cu -o replay
./replay 4629 <cases.txt >output/time.csv
if [[ $1 = 5080 ]]; then
  nvcc "${flags[@]}" -DPROFILE replay.cu -o profile
  ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
  "$ncu" --version >output/ncu.txt
  "$ncu" --replay-mode app-range --cache-control none --clock-control none \
    --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
    --csv --page raw --log-file output/counters.csv ./profile 4525 <cases.txt >output/counter.csv
  gzip -n output/counters.csv
fi
cuobjdump -res-usage replay >output/resources.txt
nvidia-smi -q >output/after.txt
