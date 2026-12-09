#!/usr/bin/env bash
# Run on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 is unreachable, unless another server is specified).
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${BUILD_DIR:-build/regression/openbpu4_adapter}
mkdir -p "$build"
verilator --lint-only --assert -Wall --top-module openbpu4_tc -f rtl/openbpu4/files.f
verilator --binary --timing --assert -DOPENBPU4_TC_TEST_STALLS -j "${JOBS:-4}" \
    --top-module tb_openbpu4_tc --Mdir "$build" -f rtl/openbpu4/files.f \
    test/openbpu4_adapter/tb_openbpu4_tc.sv
"$build/Vtb_openbpu4_tc"
