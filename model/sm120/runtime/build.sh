#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${RUNTIME_DIR}/build"
CXX_BIN="${CXX:-c++}"
CXXFLAGS=(-std=c++17 -O2 -Wall -Wextra -Werror -pedantic)

if ! printf '#include <cstdint>\n' | "${CXX_BIN}" "${CXXFLAGS[@]}" -x c++ -fsyntax-only - >/dev/null 2>&1; then
  if [[ "$(uname -s)" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1; then
    SDK_PATH="$(xcrun --show-sdk-path 2>/dev/null || true)"
    if [[ -n "${SDK_PATH}" && -d "${SDK_PATH}/usr/include/c++/v1" ]]; then
      CXXFLAGS+=(-nostdinc++ -isystem "${SDK_PATH}/usr/include/c++/v1")
    fi
  fi
fi

mkdir -p "${BUILD_DIR}"

"${CXX_BIN}" "${CXXFLAGS[@]}" \
  "${RUNTIME_DIR}/memory/l2.cpp" \
  "${RUNTIME_DIR}/lowered.cpp" \
  "${RUNTIME_DIR}/engine.cpp" \
  "${RUNTIME_DIR}/main.cpp" \
  -o "${BUILD_DIR}/sm120-engine"

"${CXX_BIN}" "${CXXFLAGS[@]}" \
  "${RUNTIME_DIR}/memory/l2.cpp" \
  "${RUNTIME_DIR}/lowered.cpp" \
  "${RUNTIME_DIR}/engine.cpp" \
  "${RUNTIME_DIR}/tests/test_main.cpp" \
  -o "${BUILD_DIR}/sm120-engine-tests"

echo "${BUILD_DIR}/sm120-engine"
echo "${BUILD_DIR}/sm120-engine-tests"
