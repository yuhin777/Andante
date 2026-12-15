#!/usr/bin/env bash
# Build the seven linked images and freeze input arenas before either arm runs.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: build-inputs.sh OUTPUT {csa24|csa24x32|csa88|dots3}" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source "$here/profile.sh" "$2"
kernels=$here/../kernels
checks=$here/../test/kernel
mkdir -p "$1"
out=$(cd "$1" && pwd)
flags=(-std=c++17 -ffp-contract=off -Wall -Wextra -Werror -O3)
if ((DOTS3)); then
    "$kernels/dots3/assemble.sh" "$out"
    python3 -B "$checks/check_commands.py" "$out"
    "${CXX:-c++}" "${flags[@]}" "$here/dots3/fixture.cpp" -o "$out/fixture"
    "$out/fixture" prepare "$out"
    (cd "$out" && sha256sum input.bin expected/* common.inc */code.bin */kernel.nm */main.bin > SHA256SUMS)
else
    "$kernels/csa/assemble.sh" "$out" "$HISTORY" "$HEAD_BATCHES"
    case ${CSA_SCHEDULE:-reference} in
        overlap|combined) check=check_schedule.py ;;
        *) check=check_issuer.py ;;
    esac
    python3 -B "$checks/$check" "$out" "$HEAD_BATCHES" >"$out/issuer.log"
    "${CXX:-c++}" "${flags[@]}" -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES" \
        "$here/fixture.cpp" -o "$out/fixture"
    "$out/fixture" prepare "$out" "$HISTORY"
fi
