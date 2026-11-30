#!/usr/bin/env bash
# Run on the RTL host with the Chipyard software dependencies on PATH.
set -euo pipefail
artifact=$(realpath "$1")
config=${2:-VirgoHopperConfig}
case "$config" in
    VirgoHopperConfig|VirgoFlashConfig) ;;
    *) echo "Unknown Virgo configuration: $config" >&2; exit 2 ;;
esac
tools_dir=$(cd "$(dirname "$0")" && pwd)
chipyard="$artifact/chipyard"
vortex="$chipyard/generators/radiance/src/main/resources/vsrc/vortex"
softfloat="$vortex/third_party/softfloat/build/Linux-x86_64-GCC"
make -j"${JOBS:-8}" -C "$softfloat"
cd "$chipyard/sims/verilator"
make CONFIG="$config" verilog "vortex_vsrc.$config"
filelist="$PWD/generated-src/chipyard.harness.TestHarness.$config/sim_files.common.f"
python3 "$tools_dir/prepare-verilator.py" "$filelist"
model_dir="$(dirname "$filelist")/chipyard.harness.TestHarness.$config"
make -j"${JOBS:-8}" "$model_dir/VTestDriver.mk" CONFIG="$config" \
    CHIPYARD_VERILATOR_FLAGS='--assert -Wno-BLKANDNBLK' \
    VERILATOR_PREPROC_DEFINES='+define+VERILATOR +define+ASSERT_VERBOSE_COND=!TestDriver.reset' \
    EXT_INCDIRS="$vortex/third_party/fpnew/src/common_cells/include" \
    EXTRA_SIM_LDFLAGS="$softfloat/softfloat.a"
python3 "$tools_dir/reset-driver.py" "$model_dir/VTestDriver__main.cpp"
make -C "$model_dir" -j"${JOBS:-8}" -f VTestDriver.mk
