#!/usr/bin/env bash
# Pure CPU checks using the same prepared directory consumed by the board host.
set -euo pipefail
if [[ $# != 3 ]]; then echo "Usage: test.sh PROFILE INPUT NEW_OUTPUT_DIR" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
if [[ ${OB4_ONE:-0} == 1 ]]; then
    case "$1" in
        csa) csa=1;;
        token|fp8) csa=0;;
        *) echo "Use OB4_ONE=1 test.sh csa|token|fp8 INPUT NEW_OUTPUT_DIR" >&2; exit 2;;
    esac
    flags=(-DOB4_STREAM -DCSA="$csa" -I"$2")
else
    source "$here/../../sim/profile.sh" "$1"
    flags=(-DDOTS3="$DOTS3" -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES")
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
    "${flags[@]}" \
    "$here/test.cpp" -o "$work/test"
"$work/test" "$2" "$3"
cmp "$3/mixed.bin" "$3/serial.bin"
