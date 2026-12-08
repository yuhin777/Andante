#!/usr/bin/env bash
# Run the standalone hardware tests followed by panel and image contracts.
set -euo pipefail
cd "$(dirname "$0")"
bash ../../../../model/hybrid/hardware/check.sh "$@"
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
    ../attention/panels_test.cpp -o "$out/panels"
"$out/panels"
python3 -B manifest_test.py
