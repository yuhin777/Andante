#!/usr/bin/env bash
# Rebuild the immutable 88 Ki CSA inputs on the SM120 host. No RTL replay.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
v2=experiments/level3-rtl/e12-kernel-performance/v2
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-align"}
mkdir -p "$OB4_BUILD"
"$here/native.sh"
out=$OB4_BUILD/inputs
mkdir "$out"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -DHISTORY=90112 -DHEAD_BATCHES=8 \
    "$v2/fixture.cpp" -o "$OB4_BUILD/fixture"
"$OB4_BUILD/fixture" prepare "$out" 90112 > "$OB4_BUILD/prepare.log"
tail -1 "$OB4_BUILD/prepare.log"
(cd "$out" && sha256sum *.bin)
python3 -B "$here/check_csa.py" "$out" "$OB4_BUILD/csa.txt"
sha256sum "$OB4_BUILD/csa.txt"
"$OB4_BUILD/native_k32" "$OB4_BUILD/csa.txt" --csa88
