#!/usr/bin/env bash
# Run on ProArt after integration/vortex/prepare.sh and toolchain installation.
set -euo pipefail
export ANDANTE_ROOT
ANDANTE_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
build_dir=${VORTEX_BUILD:-$ANDANTE_ROOT/build/vortex-rv32}
source_dir=${VORTEX_SOURCE:-$ANDANTE_ROOT/build/vortex}
test_dir=$build_dir/tests/regression/vortex_blackwell_msa
export CONFIGS="-DVX_CFG_VORTEX_BLACKWELL_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_SIMD_WIDTH=32 -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_LMEM_LOG_SIZE=16 -DVX_BLACKWELL_TRACE -DVX_BLACKWELL_METRICS"
export THREADS=${THREADS:-2}
mkdir -p "$test_dir"
cp "$ANDANTE_ROOT/integration/vortex/msa/Makefile" "$test_dir/"
make -C "$source_dir/third_party" softfloat ramulator
make -C "$build_dir/hw" all
make -C "$test_dir" all runtime-rtlsim
(cd "$test_dir" && LD_LIBRARY_PATH="$build_dir/sw/runtime:${LD_LIBRARY_PATH:-}" VORTEX_DRIVER=rtlsim ./vortex_blackwell_msa > msa.log 2>&1)
python3 "$ANDANTE_ROOT/integration/vortex/msa/check_trace.py" --require-sync "$test_dir/msa.log"
