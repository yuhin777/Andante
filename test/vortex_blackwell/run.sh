#!/usr/bin/env bash
# Execute on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 is unreachable, unless another server is specified). Build products stay under build/.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
build=${VBW_BUILD_DIR:-"${ALLEGRO_BUILD_DIR:-"$repo/build/regression"}/vortex_blackwell"}
mkdir -p "$build/vectors"
build=$(cd "$build" && pwd)
jobs=${JOBS:-4}

if [[ ${VBW_SKIP_LINT:-0} != 1 ]]; then
    echo "=== Verilator strict lint (-Wall, zero waivers): vbw_subsystem_top (ENABLE_TEST_STALLS=0 & 1) ==="
    verilator --lint-only --assert -Wall \
        --top-module vbw_subsystem_top -f rtl/vortex_blackwell/files.f
    verilator --lint-only --assert -Wall -GENABLE_TEST_STALLS="1'b1" \
        --top-module vbw_subsystem_top -f rtl/vortex_blackwell/files.f
    echo "PASS lint vbw_subsystem_top"
fi

echo "=== Generating deterministic golden vectors ==="
python3 test/vortex_blackwell/reference.py --out-dir "$build/vectors"

benches=(
    tb_ack_boundary
    tb_row_group_transition
    tb_layout_arithmetic
    tb_arbitration_stress
    tb_cross_cmd_handoff
    tb_delayed_completion
)

for tb in "${benches[@]}"; do
    echo "=== Building and running $tb ==="
    verilator --binary --timing --assert -j "$jobs" \
        --top-module "$tb" --Mdir "$build/$tb" \
        -f rtl/vortex_blackwell/files.f "test/vortex_blackwell/$tb.sv"
    "$build/$tb/V$tb" "+VEC_DIR=$build/vectors"
done

for tb in tb_arbitration_stress tb_cross_cmd_handoff; do
    echo "=== Building and running $tb (ENABLE_TEST_STALLS=0 production path) ==="
    verilator --binary --timing --assert -j "$jobs" \
        -GENABLE_TEST_STALLS="1'b0" \
        --top-module "$tb" --Mdir "$build/${tb}_prod" \
        -f rtl/vortex_blackwell/files.f "test/vortex_blackwell/$tb.sv"
    "$build/${tb}_prod/V$tb" "+VEC_DIR=$build/vectors"
done

echo "=== Negative vector-corruption check: tb_layout_arithmetic +CORRUPT_VEC ==="
corrupt_log="$build/tb_layout_arithmetic/corrupt_vec.log"
if (ulimit -c 0 && "$build/tb_layout_arithmetic/Vtb_layout_arithmetic" \
        "+VEC_DIR=$build/vectors" "+CORRUPT_VEC") >"$corrupt_log" 2>&1; then
    echo "Expected mismatch failure in tb_layout_arithmetic +CORRUPT_VEC" >&2
    exit 1
fi
if ! grep -Fq -- "TMEM mismatches" "$corrupt_log"; then
    cat "$corrupt_log" >&2
    exit 1
fi
echo "PASS tb_layout_arithmetic +CORRUPT_VEC (mismatch detected)"

echo "PASS all 6 Vortex Blackwell acceptance tests + negative vector check"
