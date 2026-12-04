#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 || ( $1 != baseline && $1 != integrated ) ]]; then
  echo "usage: $0 baseline|integrated NUTCORE.v BUILD_DIR" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mode=$1
rtl=$2
generated=$(cd "$(dirname "$rtl")" && pwd)
build=$3
rtl="$generated/$(basename "$rtl")"
mkdir -p "$build"
build=$(cd "$build" && pwd)
python3 "$here/kernel.py" "$mode" "$build"
cd "$here/../.."
sources=()
if [[ $mode == integrated ]]; then
  sources+=(-f rtl/openbpu4/files.f "$here/adapter_monitor.sv")
fi
"${VERILATOR:-verilator}" --binary --timing -Wno-fatal -Wno-PINMISSING \
  --top-module kernel_tb --Mdir "$build/obj" -j "${JOBS:-4}" \
  -y "$generated" "$rtl" "${sources[@]}" "$here/kernel_tb.sv"
if ! "$build/obj/Vkernel_tb" "+image=$build/kernel.hex" > "$build/kernel.log" 2>&1; then
  tail -n 8 "$build/kernel.log" >&2
  exit 1
fi
python3 "$here/check_kernel.py" "$mode" "$build"
if [[ $mode == integrated ]]; then
  cross_k="$build/cross-k"
  python3 "$here/kernel.py" cross-k "$cross_k"
  "$build/obj/Vkernel_tb" "+image=$cross_k/kernel.hex" > "$cross_k/kernel.log" 2>&1
  python3 "$here/check_kernel.py" cross-k "$cross_k"
fi
