#!/usr/bin/env bash
# Reuse the verified two-panel object from the tail build.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$(realpath "$here/../../../../../tools/flashgpu-sim/andante-sm120")
build=$(realpath "${1:?hybrid runtime}")
tail=$(realpath "${2:?attention build}")
capture=$(realpath "${3:?seed-713 capture}")
native=$(realpath "${4:?native seed-713 Q85 reference}")
mkdir "${5:?new output directory}"
out=$(realpath "$5")
nvcc -std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math \
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
    -I"$model/attention" -DANDANTE_PANELS=2 -cudart shared "$tail/p2.o" "$here/paired.cu" -o "$out/paired"
python3 -B "$model/manifest.py" create "$out/paired" andante_attention "$out/paired.json" \
    --schedule "$here/schedule.json" --rows 4 --slots 6 --panels 2
mkdir "$out/image"
(cd "$out/image" && cuobjdump -xptx all -xelf all "$out/paired")
ptx=$(grep -l andante_idx_submit: "$out/image"/*.sm_120a.ptx)
python3 -B "$model/manifest.py" verify "$out/paired" "$ptx" "$out/paired.json"
cp -R "$build/sparse-5090" "$out/two-row"
(
    cd "$build/simulator"
    source setup_environment
    cd "$out/two-row"
    ldd "$out/paired" > ldd.txt
    lib=$(awk '$1=="libcudart.so.13" {print $3}' ldd.txt)
    test "$(realpath "$lib")" = "$(realpath "$build/simulator/lib/$GPGPUSIM_CONFIG/libcudart.so")"
    sha256sum "$lib" "$out/paired" "$out/paired.json" "$tail/p2.o" "$capture/manifest.json" \
        *.config *.icnt *.rules >identity.sha256
    export ANDANTE_MANIFEST="$out/paired.json"
    rc=0
    "$out/paired" "$capture" > simulation.log 2>&1 || rc=$?
    echo "$rc" > simulation.exit
    exit "$rc"
)
python3 -B "$here/check.py" "$out" "$capture" "$native" > "$out/validation.json"
cat "$out/validation.json"
