#!/usr/bin/env bash
# Package the same standalone RV64D arithmetic RTL for simulation and synthesis.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
out=${OB4_BUILD:-$repo/build/openbpu4-baseline}
mkdir -p "$out"
out=$(cd "$out" && pwd)
fpu="$out/VortexFPU.sv"
pin=7fe19369587c087f902c3e2bc2add612aa910a95
if [[ ${1:-} == --if-needed && -s $fpu && $fpu -nt $here/prepare-fpu.sh &&
      $fpu -nt $here/vortex-fpu.patch ]]; then
    exit 0
fi

src=${VORTEX_SOURCE:-$repo/build/vortex}
if [[ ! -e $src ]]; then
    git clone --branch v3.0 --depth 1 https://github.com/vortexgpgpu/vortex.git "$src"
fi
# Read only the pinned commit, even if the RV32 integration patched this checkout.
work=$(mktemp -d "$out/vortex-fpu.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
git -C "$src" archive "$pin" VX_config.toml VX_types.toml ci/gen_config.py hw/rtl LICENSE |
    tar -x -C "$work"
cd "$work"
patch -p1 --fuzz=0 < "$here/vortex-fpu.patch"
export XLEN=64
python3 ci/gen_config.py --config VX_config.toml --output VX_config.vh --format verilog
python3 ci/gen_config.py --config VX_types.toml --output VX_types.vh --format verilog --resolved

# Keep upstream packages and control logic together with their arithmetic units.
# Inferring DSP multipliers does not select the vendor flush-to-zero FPU.
cd hw/rtl
libs=(async_ram_patch csa_32 csa_42 csa_tree cyclic_arbiter demux dp_ram
      elastic_buffer fifo_queue find_first generic_arbiter gto_arbiter ks_adder
      lzc matrix_arbiter onehot_encoder pe_serializer pending_size pipe_buffer
      pipe_register placeholder priority_arbiter priority_encoder rr_arbiter
      scan shift_register stream_arb stream_buffer stream_switch wallace_mul)
units=(fp_classifier fp_rounding fma_unit_rtl fma_unit fdivsqrt_unit fcvt_unit fncp_unit fpu_std)
sources=(VX_gpu_pkg.sv fpu/VX_fpu_pkg.sv)
for lib in "${libs[@]}"; do sources+=("libs/VX_$lib.sv"); done
for unit in "${units[@]}"; do sources+=("fpu/VX_$unit.sv"); done
verilator -E -P --pp-comments -I../.. -I. -Ifpu -DVX_CFG_XLEN=64 -DVX_CFG_XLEN_64 \
    -DVX_CFG_NUM_THREADS=8 -DVX_CFG_FPU_TYPE_STD -DVX_CFG_FPU_USE_DSP=1 \
    "${sources[@]}" > "$work/VortexFPU.sv"
cp "$work/LICENSE" "$out/VortexFPU.LICENSE"
mv "$work/VortexFPU.sv" "$fpu"
