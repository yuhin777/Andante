#!/usr/bin/env bash
# Pure CPU checks using the same prepared directory consumed by the board host.
set -euo pipefail
if [[ $# != 3 ]]; then echo "Usage: test.sh PROFILE INPUT NEW_OUTPUT_DIR" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../sim/profile.sh" "$1"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
    -DDOTS3="$DOTS3" -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES" \
    "$here/test.cpp" -o "$work/test"
"$work/test" "$2" "$3"
cmp "$3/mixed.bin" "$3/serial.bin"
