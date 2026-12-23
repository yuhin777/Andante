#!/usr/bin/env bash
# Reassign only the per-hart Main, mapping and gather traces in the reference.
# Keep the original request images, CPU attention, selection and rank checks.
set -euo pipefail
out=$(realpath "$1")
input=$out/input
read -r family model length requests heads <"$out/shape"
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$out/folded"
ref=$out/folded
if [[ $family == csa ]];then
    sed 's/auto\& core = cores\[r%2\]/auto\& core = cores[r\/2]/' "$input/fixture.cpp" >"$ref/fixture.cpp"
    grep -Fq 'auto& core = cores[r/2]' "$ref/fixture.cpp"
    c++ -std=c++17 -O3 -ffp-contract=off -I"$input" -Iopenbpu4/test/kernel/reference "$ref/fixture.cpp" -o "$ref/oracle"
    cp "$input/fixture" "$input/layout.h" "$ref/"
else
    if [[ $family == token ]];then
        source_dir=$input/src
        inc=(-DOB4_BOARD=0 -I"$source_dir" -Iopenbpu4/sim/dots3)
    else
        source_dir=$input
        inc=(-I"$here/fp8" -Iopenbpu4)
    fi
    sed -e '/addresses(\|\.attention(/s/\[r%2\]/[r\/2]/g' "$source_dir/fixture.cpp" >"$ref/fixture.cpp"
    test "$(grep -Fc '[r/2]' "$ref/fixture.cpp")" = 2
    c++ -std=c++17 -O3 -ffp-contract=off -pthread -I"$input" "${inc[@]}" "$ref/fixture.cpp" -o "$ref/fixture"
    "$ref/fixture" prepare "$ref"
    for f in input.bin expected/{ids,attention,scores}.bin;do
        cmp "$input/$f" "$ref/$f"
    done
fi
echo "PASS $model folded reference"
