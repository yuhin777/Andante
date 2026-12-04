#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 || $1 != integrated ]]; then
  echo "usage: $0 integrated NUTCORE.v BUILD_DIR" >&2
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
sources=(-f rtl/openbpu4/files.f "$here/adapter_monitor.sv" integration/openbpu4/msa/result_monitor.sv)
"${VERILATOR:-verilator}" --binary --timing -Wno-fatal -Wno-PINMISSING \
  --top-module kernel_tb --Mdir "$build/obj" -j "${JOBS:-4}" \
  -y "$generated" "$rtl" "${sources[@]}" "$here/kernel_tb.sv"
run_kernel() {
  local scenario=$1 case_dir=$2 status=0
  local args=("+image=$case_dir/kernel.hex")
  if [[ $scenario == dxa || $scenario == barrier ]]; then args+=(+trace_phases); fi
  if [[ $scenario == dma || $scenario == dxa || $scenario == tmem-a || $scenario == barrier ]]; then args+=(+trace_dma); fi
  if [[ $scenario == integrated ]]; then args+=(+msa_trace +trace_lsu); fi
  if [[ -e "$case_dir/dram.hex" ]]; then args+=("+dram=$case_dir/dram.hex"); fi
  # Chisel prints to stderr and the SV monitors print to stdout. Redirect
  # separately so a buffered flush cannot split another monitor's trace line.
  "$build/obj/Vkernel_tb" "${args[@]}" > "$case_dir/backend.log" \
    2> "$case_dir/host.log" || status=$?
  cat "$case_dir/backend.log" "$case_dir/host.log" > "$case_dir/kernel.log"
  if (( status != 0 )); then
    tail -n 8 "$case_dir/backend.log" "$case_dir/host.log" >&2
    return "$status"
  fi
  python3 "$here/check_kernel.py" "$scenario" "$case_dir"
}
run_kernel "$mode" "$build"
for scenario in attention-arithmetic fma-zero cross-k queue d-base window mx dma dxa tmem-a shuffle barrier; do
  case_dir="$build/$scenario"
  python3 "$here/kernel.py" "$scenario" "$case_dir"
  run_kernel "$scenario" "$case_dir"
done

python3 "$here/end_progress.py" "$build/obj/Vkernel_tb" "$build/end-progress"
python3 "$here/lsu_mmio.py" "$build/obj/Vkernel_tb" "$build/lsu-mmio"
python3 "$here/phase_capacity.py" "$build/obj/Vkernel_tb" "$build/phase-capacity"
for fixture in dxa bf16 mxfp4 fp_infinity; do
  python3 "$here/wrappers/run.py" "$build/obj/Vkernel_tb" "$here/wrappers/$fixture.c" "$build/wrappers/$fixture"
done
