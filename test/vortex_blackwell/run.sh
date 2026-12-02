#!/usr/bin/env bash
# Execute on the RTX 5080 verification host. Build products stay under build/.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
build=${VBW_BUILD_DIR:-"${ALLEGRO_BUILD_DIR:-"$repo/build/regression"}/vortex_blackwell"}
mkdir -p "$build/vectors"
build=$(cd "$build" && pwd)
jobs=${JOBS:-4}

lint_flags=(
    -Wno-DECLFILENAME
    -Wno-PINCONNECTEMPTY
    -Wno-UNUSEDSIGNAL
    -Wno-UNUSEDPARAM
    -Wno-GENUNNAMED
)

echo "=== Verilator strict lint: vbw_subsystem_top ==="
verilator --lint-only --assert -Wall "${lint_flags[@]}" \
    --top-module vbw_subsystem_top -f rtl/vortex_blackwell/files.f
echo "PASS lint vbw_subsystem_top"

echo "=== Generating deterministic golden vectors ==="
python3 test/vortex_blackwell/reference.py --out-dir "$build/vectors"

benches=(
    tb_row_group_transition
    tb_layout_arithmetic
    tb_arbitration_stress
    tb_cross_cmd_handoff
    tb_delayed_completion
)

for tb in "${benches[@]}"; do
    echo "=== Building and running $tb ==="
    verilator --binary --timing --assert -j "$jobs" "${lint_flags[@]}" \
        --top-module "$tb" --Mdir "$build/$tb" \
        -f rtl/vortex_blackwell/files.f "test/vortex_blackwell/$tb.sv"
    "$build/$tb/V$tb" "+VEC_DIR=$build/vectors"
done

echo "PASS all 5 Vortex Blackwell acceptance tests"
