#!/bin/bash
set -euo pipefail
board=$1 cohort=$2
if [[ "$2" = confirm ]]; then
  test "$board" = 5080
  cohort=train
fi
mkdir output
cp *.sh *.py *.cu *.json *.md *.txt output/
tar xzf inputs.tar.gz
sha256sum inputs.tar.gz *.py *.cu *.json *.sh >output/code.sha256
nvidia-smi -q >output/before.txt
nvcc --version >output/cuda.txt
nvcc -O3 -std=c++17 -Xcompiler -fPIC --shared -arch=sm_120 -lineinfo -Xptxas=-v proxy.cu -o proxy.so
cuobjdump -res-usage proxy.so >output/resources.txt
if command -v nvdisasm >/dev/null; then cuobjdump -sass proxy.so >output/proxy.sass; fi
if [[ "$board" = 5080 ]]; then
  images=$HOME/.cache/flashinfer/0.7.6/120f/cached_ops
  python -B - "$cohort" <<'PY'
from pathlib import Path
import json, sys
from pack import decode
jobs=Path.home()/'.local/share/remote-rtx5080/runs'
for key in json.loads(Path('design.json').read_text())[sys.argv[1]]:
    p=Path('addresses')/key/'first.i32'
    p.parent.mkdir(parents=True,exist_ok=True)
    if key.startswith('400000/'):
        p.write_bytes((jobs/'andante-main-proxy-1221-of4a/work'/p).read_bytes())
    else:
        p.write_bytes(decode((jobs/'andante-main-proxy-1221-of2a/work/packed'/key/'group.dz').read_bytes()))
PY
else
  images=/data/andante-cache-1222
  ln -s "$images/addresses" addresses
  export PYTHONPATH="$images" LD_LIBRARY_PATH="$images:${LD_LIBRARY_PATH:-}"
fi
python -V > output/python.txt
python -m pip freeze >output/installed.txt
if [[ "$2" != confirm ]]; then
  python -B -u measure.py "$board" "$cohort" time "$images"
  if [[ "$cohort" != pilot ]]; then
    python -B -u measure.py "$board" "$cohort" repeat "$images"
  fi
fi
if [[ "$board" = 5080 ]]; then
  ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
  "$ncu" --version >output/ncu.txt
  "$ncu" --replay-mode app-range --cache-control none --clock-control none \
   --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
   --csv --page raw --log-file output/counters.csv "$(command -v python)" -u -B measure.py "$board" "$cohort" counter "$images"
  gzip -n output/counters.csv
fi
if [[ "$2" != confirm ]]; then
  python -B -u measure.py "$board" "$cohort" trace "$images"
fi
nvidia-smi -q >output/after.txt
