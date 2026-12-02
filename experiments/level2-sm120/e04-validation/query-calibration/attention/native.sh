#!/usr/bin/env bash
# Run the captured two-CTA row with the native CUDA runtime.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
replay=$(realpath "${REPLAY_SRC:-$here/../../replay}")
object=$(realpath "${1:?full replay attention.o}")
capture=$(realpath "${2:?seed-713 capture directory}")
mkdir "${3:?fresh output directory}"
out=$(realpath "$3")
cd "$out"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
nvcc="$CUDA_INSTALL_PATH/bin/nvcc"
flags=(-std=c++17 -O3 -arch=sm_120a -cudart shared)
python3 "$replay/verify_capture.py" "$capture" >capture-check.json
"$nvcc" "${flags[@]}" -D__real_cudaLaunchKernel=measure_cudaLaunchKernel -c "$replay/attention_row.cu" -o row.o
"$nvcc" "${flags[@]}" "$here/time_row.cu" row.o "$object" -Xlinker --wrap=cudaLaunchKernel -o attention_row
sha256sum "$object" "$replay/attention_row.cu" "$here/time_row.cu" attention_row >identity.sha256
"$nvcc" --version >compiler.txt
ldd ./attention_row >runtime.txt
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version --format=csv >device.csv
TZ=UTC nvidia-smi --query-gpu=timestamp,uuid,clocks.sm,clocks.mem --format=csv -lms 10 >clocks.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
./attention_row "$capture" >events.log
if [[ -n ${NSYS:-} ]]; then
    TRACE_ROW=1 "$NSYS" profile -t cuda -s none --cpuctxsw=none --cuda-graph-trace=node \
        -c cudaProfilerApi --capture-range-end=stop -o trace ./attention_row "$capture" >profile.log 2>&1
    "$NSYS" export --type sqlite -o trace.sqlite trace.nsys-rep
    python3 "$here/extract_trace.py" trace.sqlite >activity.csv
fi
