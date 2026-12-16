#!/usr/bin/env bash
# Exercise orchestration in a private tree. No vendor tools, FPGA or RTL required.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
mkdir -p bin openbpu4/{fpga,tools,rtl}
echo openbpu4/rtl/stub.sv >openbpu4/rtl/files.f
touch openbpu4/rtl/stub.sv openbpu4/tools/vortex-fpu.patch
cp -R "$src" openbpu4/fpga/u250
export PATH="$work/bin:$PATH" OB4_BUILD="$work/build"
unset ENABLE_FOLD
if command -v gsha256sum >/dev/null; then ln -s "$(command -v gsha256sum)" bin/sha256sum; fi
cat >openbpu4/tools/prepare-fpu.sh <<'END'
#!/bin/bash
set -eu
echo source >"$OB4_BUILD/VortexFPU.sv"
END
cat >bin/vivado <<'END'
#!/bin/bash
set -eu
echo "$*" >command
case "$*" in
    *package.tcl*)
        test -s VortexFPU.sv
        mkdir -p u250_ip/openbpu4_xrt
        cd u250_ip
        echo "$ENABLE_FOLD" >openbpu4_xrt/kernel.xml
        zip -q openbpu4_xrt.xo openbpu4_xrt/kernel.xml;;
    *implement.tcl*) echo route >routed.dcp; touch routed.rpt clocks.tsv reports.complete;;
    *compare.tcl*) echo compared >comparison.rpt; touch comparison.complete;;
    *) exit 2;;
esac
END
cat >bin/v++ <<'END'
#!/bin/bash
set -eu
echo "$*" >>commands
base=_x/link/vivado/vpl
case "$*" in
    *vpl.config_hw_runs*) mkdir -p _x/link;;
    *vpl.impl.opt_design*)
        mkdir -p "$base/prj/prj.runs/impl_1" "$base/.local/hw_platform/tcl_hooks"
        echo opt >"$base/prj/prj.runs/impl_1/level0_wrapper_opt.dcp"
        echo locked >"$base/.local/hw_platform/hw_bb_locked.dcp"
        touch "$base/.local/hw_platform/tcl_hooks/postopt.tcl";;
    *"--reuse_impl $PWD/route/routed.dcp"*) echo bitstream >openbpu4.xclbin;;
    *) exit 2;;
esac
END
cat >bin/xclbinutil <<'END'
#!/bin/bash
echo "$*" >>sections
END
# Audit reports separately with real Python and Tcl. Stub only vendor-dependent inputs.
cat >bin/python3 <<'END'
#!/bin/bash
set -eu
case "$*" in
    *clock.py\ _x/link) test -d _x/link;;
    *audit.py\ route) test -f verify/comparison.complete;;
    *audit.py\ image) test -s openbpu4.xclbin; echo checked;;
    *) exit 2;;
esac
END
chmod +x bin/{vivado,v++,xclbinutil,python3} openbpu4/tools/prepare-fpu.sh
reject() {
    if "$@" >unexpected.out 2>&1; then echo "Unexpected success $*" >&2; exit 1; fi
}
build=openbpu4/fpga/u250/build.sh
reject env ENABLE_FOLD=2 "$build"
"$build" --package-only
reject "$build" --package-only
echo drift >openbpu4/rtl/stub.sv
reject "$build" --link
: >openbpu4/rtl/stub.sv
"$build" --link
"$build" --route
reject "$build" --image
for arm in native andante; do
    run=$OB4_BUILD/u250/$arm
    grep -Fq " $arm" "$run/route/command"
    cp "$run/route/routed.dcp" checkpoint
    echo change >>"$run/route/routed.dcp"
    if [[ $arm == native ]]; then export ENABLE_FOLD=0; else export ENABLE_FOLD=1; fi
    test "$(cat "$run/xo.xml")" = "$ENABLE_FOLD"
    reject "$build" --verify
    cp checkpoint "$run/route/routed.dcp"
    "$build" --verify
    grep -Fq hw_bb_locked.dcp "$run/verify/command"
    echo change >>"$run/verify/comparison.rpt"
    reject "$build" --image
    echo compared >"$run/verify/comparison.rpt"
    "$build" --image
    (cd "$run"
        sha256sum --check image.sha256
        test "$(grep -Fc -- '--clock.freqHz 40000000:openbpu4_xrt_1.ap_clk' commands)" = 3
        test "$(grep -Fc 'openbpu4_xrt_1.m_axi_gmem:DDR[0]' commands)" = 3
        test "$(wc -l <sections)" -eq 8)
done
tclsh "$src/test.tcl"

# The launch test can only reach local stand-ins.
rm bin/python3
cat >bin/xbutil <<'END'
#!/bin/bash
echo xilinx_u250_gen3x16_xdma_shell_4_1 12C8FAFB-0632-499D-B1C0-C6676271B8A6
echo "Mig Calibrated : true"
END
cat >bin/board <<'END'
#!/bin/bash
set -eu
if [[ $3 == --check ]]; then exit 0; fi
mkdir "$3"
echo data >"$3/output.bin"
echo "TRANSPORT XRT image=00000000-0000-0000-0000-000000000001 bank=0"
echo "PASS $1 complete stream DDR image"
END
chmod +x bin/xbutil bin/board
export SHARED_LOCK=$work/lock
touch "$SHARED_LOCK"
launcher="$src/../host/run.sh"
(cd "$run"
    hash=$(sha256sum openbpu4.xclbin | cut -c1-64)
    cat >image.json <<END
{"verified":true,"sha256":"$hash","arm":"andante","mhz":40,"bank":0,
"interface":"a8880c2311a2a42b5fb76899d385acee","uuid":"00000000-0000-0000-0000-000000000001"}
END
    sha256sum openbpu4.xclbin image.json >image.sha256)
reject "$launcher" native bin/board fixture wrong slot "$run"
"$launcher" mixed bin/board fixture good slot "$run"
sha256sum -c good/output.sha256
echo changed >>"$run/openbpu4.xclbin"
reject "$launcher" mixed bin/board fixture changed slot "$run"
test ! -e changed/raw && test ! -e wrong/raw
