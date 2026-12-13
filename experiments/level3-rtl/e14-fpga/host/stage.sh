#!/usr/bin/env bash
# Bind the board replay to a completed, checked E12 pair. Keep the oracle
# images host-side. No trace file or expected result goes into the device BO.
set -euo pipefail
length=${1:?usage: stage.sh TOKENS E12_INPUT E12_OUT NEW_BUNDLE}
[[ $length == 24576 || $length == 49152 ]]
input=$(cd "${2:?missing E12 input directory}" && pwd)
out=$(cd "${3:?missing E12 output directory}" && pwd)
case_dir=$out/$length-full
mkdir "${4:?missing destination}"
dest=$(cd "$4" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$input"
for name in input.bin {nativeA,nativeB,scanA,scanB,mixed,attendA,attendB}/code.bin; do
    awk -v f="$name" '$2 == f {print}' "$case_dir.sha256" | sha256sum -c -
    mkdir -p "$dest/$(dirname "$name")"
    cp "$name" "$dest/$name"
done
for mode in native idle serial mixed; do
    dir=$tmp/$mode
    mkdir "$dir"
    for sample in "$case_dir/$mode"/*.bin.gz; do
        gzip -dc "$sample" >"$dir/$(basename "$sample" .gz)"
    done
    (cd "$dir" && sha256sum -c "$case_dir/$mode/samples.sha256")
    ./fixture check "$dir" "$length" "$mode" > "$dest/$mode.check"
    grep "^PASS $mode $length " "$dest/$mode.check"
    mv "$dir/output.bin" "$dest/$mode.expected.bin"
done
cd "$dest"
cmp native.expected.bin idle.expected.bin
cmp serial.expected.bin mixed.expected.bin
sha256sum input.bin */code.bin *.expected.bin *.check > SHA256SUMS
