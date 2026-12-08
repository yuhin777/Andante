#!/usr/bin/env bash
# Host-only contracts for the shared cache and Andante controllers.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# == 1 && $1 != --long ) ]]; then
    echo "Usage: $0 [--long]" >&2
    exit 2
fi
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
for test in cache_test andante/tests/{wave,score,scan}; do
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
        "$test.cpp" -o "$out/check"
    if [[ ${test##*/} == scan ]]; then "$out/check" "$@"; else "$out/check"; fi
done
