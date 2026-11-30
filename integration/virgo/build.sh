#!/usr/bin/env bash
# Build in an extracted, writable Virgo AE v1.0 tree with the Chipyard tools on PATH.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 ARTIFACT_ROOT REPRO_HELPER_DIR" >&2
    exit 2
fi
artifact=$(realpath "$1")
helpers=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
config=AllegroLiteBF16HopperConfig
cy="$artifact/chipyard"
rad="$cy/generators/radiance"
(
    cd "$helpers"
    sha256sum -c <<'SUMS'
8d3e5338e0ddc4b18ef477ad2c3a9346318473c9d8777fbd38e265937fb95ced  prepare-verilator.py
e21f9f292c6d132230b8111413b7a2c0e50ddd0cbce18799e8b1d345743a4e1a  reset-driver.py
SUMS
)

cd "$cy"
check_rev() {
    local path=$1 expected=$2
    if [[ $(git -C "$path" rev-parse HEAD) != "$expected" ]]; then
        echo "Unexpected revision in $path (expected $expected)" >&2
        exit 1
    fi
}
check_rev . aeb451707426a930ffa6d025fa195fab90b1bb8d
check_rev generators/gemmini 041342d37f656f3177007b2a6bae510cc529f59b
check_rev generators/radiance 4a0b1c05cd13da417875642408b8121ab8dbc624
check_rev "$rad/src/main/resources/vsrc/vortex" f1d0fac51869eb10b218fead7607459f96ec99b6
if ! git apply --check --reverse "$here/chipyard.patch" 2>/dev/null; then
    (cd generators && sha256sum -c <<'SUMS'
f5bce7188fddf09a98671d31d1c42169fab3e54763314a0af1539a3bc1ee224a  chipyard/src/main/scala/config/RadianceConfigs.scala
c9d358ad22520b40e96ba55e8e14dc9eb92036b0e1b10e0de67c2ed767af325e  radiance/src/main/scala/radiance/tile/RadianceCluster.scala
40db7f3ec9930b1b1c2adb9e94d2515dfd1620bf0a38b8422adc3a6586cd4f86  radiance/src/main/scala/radiance/tile/VirgoSharedMemComponents.scala
cc2e89f5f1b74185ce68075f1394c7662c3d473e26b769e2c614be92e6a43bf7  radiance/src/main/scala/radiance/subsystem/Configs.scala
14d8d4697c885fe7e9ad306b04c308884e0e493f3f684a4e96fb784f0dd3fa2d  radiance/radiance.mk
4faf46db41aa48684d2297a8ffb58e0459d9f40163ebbaa971359aea1a00199e  radiance/src/main/resources/vsrc/vortex/hw/rtl/core/VX_csr_unit.sv
SUMS
    )
    patch --batch --forward --fuzz=0 -p1 < "$here/chipyard.patch"
fi
install -C -m 644 "$here/AllegroLite.scala" "$rad/src/main/scala/radiance/tile/AllegroLite.scala"
# One resource preserves package-before-module ordering through FIRRTL's file list.
sources="$rad/src/main/resources/vsrc/allegro_lite_sources.sv"
assembled=$(mktemp)
trap 'rm -f "$assembled"' EXIT
while IFS= read -r name; do
    cat "$repo/$name"
    echo
done < "$repo/rtl/allegro_lite/files.f" > "$assembled"
install -C -m 644 "$assembled" "$sources"

vortex="$rad/src/main/resources/vsrc/vortex"
softfloat="$vortex/third_party/softfloat/build/Linux-x86_64-GCC"
make -j"${JOBS:-8}" -C "$softfloat"
cd "$cy/sims/verilator"
make CONFIG="$config" verilog "vortex_vsrc.$config"
long_name="chipyard.harness.TestHarness.$config"
generated="$PWD/generated-src/$long_name"
python3 "$helpers/prepare-verilator.py" "$generated/sim_files.common.f"
model="$generated/$long_name"
make -j"${JOBS:-8}" "$model/VTestDriver.mk" CONFIG="$config" \
    CHIPYARD_VERILATOR_FLAGS='--assert -Wno-BLKANDNBLK' \
    VERILATOR_PREPROC_DEFINES='+define+VERILATOR +define+ASSERT_VERBOSE_COND=!TestDriver.reset' \
    EXT_INCDIRS="$vortex/third_party/fpnew/src/common_cells/include" \
    EXTRA_SIM_LDFLAGS="$softfloat/softfloat.a"
python3 "$helpers/reset-driver.py" "$model/VTestDriver__main.cpp"
make -C "$model" -j"${JOBS:-8}" -f VTestDriver.mk
test -x "simulator-chipyard.harness-$config"
