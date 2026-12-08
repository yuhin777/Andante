#!/usr/bin/env bash
# Build in a checkout or a flat remote staging directory containing the model headers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-./replay}
model=${MODEL_DIR:-"$here/../../../hardware/andante"}
hardware="$here/../../../hardware"
if [[ -f "$here/cache.hpp" ]]; then hardware=$here; fi
if [[ -f "$here/scan.h" && -z "${MODEL_DIR:-}" ]]; then model=$here; fi
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python3 "$here/reader_adapter.py" "$model/scan.h" "$build/reader.h"
flags=(-std=c++17 -O3 -march=native -Wall -Wextra -pthread -I"$build" -I"$here" -I"$hardware" -I"$model")
"${CXX:-c++}" "${flags[@]}" "$hardware/cache_test.cpp" -o "$build/cache_test"
"$build/cache_test"
"${CXX:-c++}" "${flags[@]}" "$here/measurement_test.cpp" -o "$build/measurement_test"
"$build/measurement_test"
"${CXX:-c++}" "${flags[@]}" "$here/joint.cpp" -o "$out"
