#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}
out="$OB4_BUILD/fp_profile"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
verilator --binary --timing --assert --output-split 18000 --output-split-cfuncs 300 \
  --build-jobs "${JOBS:-4}" --top-module tb_fp_profile --Mdir "$out" \
  "$OB4_BUILD/VortexFPU.sv" rtl/openbpu4/baseline/openbpu4_simt_fpu.sv "$here/tb_fp_profile.sv"
"$out/Vtb_fp_profile"
