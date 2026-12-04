#!/usr/bin/env bash
set -euo pipefail
export ANDANTE_ROOT
ANDANTE_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
build_dir=${VORTEX_BUILD:-$ANDANTE_ROOT/build/vortex-rv32}
source_dir=${VORTEX_SOURCE:-$ANDANTE_ROOT/build/vortex}
export CONFIGS="-DVX_CFG_VORTEX_BLACKWELL_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_SIMD_WIDTH=32 -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_LMEM_LOG_SIZE=16 ${VORTEX_BLACKWELL_CONFIGS:-}"
export THREADS=${THREADS:-2}
make -C "$source_dir/third_party" softfloat ramulator
make -C "$build_dir/hw" all
make -C "$build_dir/tests/regression/vortex_blackwell_smoke" all
smoke_dir="$build_dir/tests/regression/vortex_blackwell_smoke"
if [[ " $CONFIGS " == *" -DVX_BLACKWELL_TRACE "* && " $CONFIGS " == *" -DVX_BLACKWELL_METRICS "* ]]; then
    make -C "$smoke_dir" run-rtlsim | tee "$build_dir/blackwell-smoke-trace.log"
    python3 "$ANDANTE_ROOT/integration/vortex/checks/smoke_trace.py" "$build_dir/blackwell-smoke-trace.log"
    make -C "$build_dir/sim/rtlsim" -f Makefile -f "$ANDANTE_ROOT/integration/vortex/checks/window.mk" window-fairness
else
    make -C "$smoke_dir" run-rtlsim
fi
