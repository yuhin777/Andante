#!/usr/bin/env bash
# Build native-only controls in an external directory. Never launch a marked binary.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$(cd "${MODEL_DIR:-$here/../../../../../tools/flashgpu-sim/andante-sm120}" && pwd)
fi=$(cd "${1:?FlashInfer checkout}" && pwd)
mkdir -p "${2:?Output directory}"
out=$(cd "$2" && pwd)
shift 2
if (( $# == 0 )); then set -- consumer trace; fi
cd "$out"
python3 -B "$model/attention/adapt.py" "$fi/include" generated
python3 -B "$here/generate.py" "$model/attention/persistent.cu" . "$@"
cp "$here/stock.cu" .
sha256sum "$model/../../../model/hybrid/hardware/andante/types.h" "$model"/attention/{persistent.cu,tile.h,panels.h,adapt.py} \
  "$here"/{entry.cuh,stock.cu,generate.py,build.sh} generated/*.inc *.cu > sources.sha256
nvcc --version > compiler.txt
compile() {
  local name=$1
  nvcc -std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math \
    -gencode arch=compute_120a,code=sm_120a -Xptxas=-v -Xcompiler=-fPIC -cudart shared -shared \
    -I"$fi/include" -I"$model/attention" -Igenerated -I"$here" "$name.cu" -o "$name.so" \
    > "$name.log" 2>&1 || { tail -n 40 "$name.log" >&2; return 1; }
  cuobjdump --dump-sass "$name.so" | gzip -1 > "$name.sass.gz"
  echo "$name $(grep -m1 'spill stores' "$name.log")"
}
pids=()
join_jobs() { local p; for p in "${pids[@]}"; do wait "$p"; done; pids=(); }
for name in stock "$@"; do
  compile "$name" &
  pids+=("$!")
  if (( ${#pids[@]} >= ${JOBS:-3} )); then join_jobs; fi
done
join_jobs
sha256sum *.so > binaries.sha256
