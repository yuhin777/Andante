#!/bin/bash
set -eu -o pipefail
out="$PWD/out"
mkdir "$out"
finish() {
    rc=$?
    echo "$rc" > "$out/exit"
    (cd "$out" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
    exit 0
}
trap finish EXIT
cd src
ln -s "$MAPS" maps
case "$1" in
    84) cache=64 ;;
    170) cache=96 ;;
    *) exit 1 ;;
esac
python -V
nvcc --version
nvcc -std=c++17 -arch=sm_120 -O3 --shared -Xcompiler -fPIC -Xptxas=-v host.cu \
   "-L$(dirname "$(dirname "$(readlink -f "$(which nvcc)")")")/lib64/stubs" -lcuda -o "$out/host.so"
g++ -std=c++17 -Wall -Wextra -Werror -O3 -DTRANSFER_SMS="$1" -DTRANSFER_MIB="$cache" solo.cpp -o "$out/solo"
python -B -u hybrid.py "$out" "$1" solo
python -B -u hybrid.py "$out" "$1" joint
if [[ "$1" = 84 ]]; then
    /opt/nvidia/nsight-compute/2026.2.1/ncu --replay-mode app-range --cache-control none \
       --clock-control none --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sectors_op_read_lookup_hit.sum \
       --csv --page raw --log-file "$out/counters.csv" python -B -u hybrid.py "$out" 84 profile
fi
