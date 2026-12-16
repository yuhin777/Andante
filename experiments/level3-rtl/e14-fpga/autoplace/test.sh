#!/usr/bin/env bash
# Offline command and boundary checks. No Xilinx tools or devices needed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
mkdir bin
export PATH="$work/bin:$PATH"
printf 'fixture\n' >kernel.xo
cat >bin/v++ <<'END'
#!/usr/bin/env bash
set -eu
printf '%s\n' "$*" >>commands
base=_x/link/vivado/vpl
if [[ $* == *--to_step\ vpl.config_hw_runs* ]]; then
    mkdir -p _x/link/int
    echo "openbpu4_xrt_1 ap_clk $MHZ.00" >_x/link/int/automation_summary_pre_synthesis.txt
else
    mkdir -p "$base/prj/prj.runs/impl_1" "$base/.local/hw_platform/tcl_hooks"
    echo opt >"$base/prj/prj.runs/impl_1/level0_wrapper_opt.dcp"
    echo locked >"$base/.local/hw_platform/hw_bb_locked.dcp"
    touch "$base/.local/hw_platform/tcl_hooks/postopt.tcl"
fi
END
cat >bin/vivado <<'END'
#!/usr/bin/env bash
set -eu
echo "$*" >command
if [[ $* == *implement.tcl* ]]; then
    echo route >routed.dcp
    touch reports.complete
else
    echo "test comparison" >comparison.rpt
    touch comparison.complete
fi
END
cat >bin/python3 <<'END'
#!/usr/bin/env bash
set -eu
[[ $1 == */clock.py && $2 == _x/link && $3 == "$MHZ" ]]
END
chmod +x bin/*
reject() {
    if "$@" >unexpected.out 2>&1; then echo "Unexpected success $*" >&2; exit 1; fi
}
reject "$here/run.sh" link bad native 50 kernel.xo
for pair in 'native 40 spread' 'andante 25 balance'; do
    read -r arm mhz recipe <<<"$pair"
    MHZ=$mhz "$here/run.sh" link "$arm" "$arm" "$mhz" kernel.xo
    test "$(grep -Fc -- "--clock.freqHz $((mhz*1000000)):openbpu4_xrt_1.ap_clk" "$arm/commands")" = 2
    test "$(grep -Fc -- 'openbpu4_xrt_1.m_axi_gmem:DDR[0]' "$arm/commands")" = 2
    reject "$here/run.sh" link "$arm" "$arm" "$mhz" kernel.xo
    "$here/run.sh" implement "$arm" "$recipe"
    reject "$here/run.sh" implement "$arm" "$recipe"
    grep -Fq " $arm $mhz $recipe" "$arm/$recipe/command"
    cp "$arm/$recipe/routed.dcp" checkpoint
    echo change >>"$arm/$recipe/routed.dcp"
    reject "$here/run.sh" compare "$arm" "$recipe"
    cp checkpoint "$arm/$recipe/routed.dcp"
    "$here/run.sh" compare "$arm" "$recipe"
    grep -Fq hw_bb_locked.dcp "$arm/$recipe/verify/command"
    echo change >>"$arm/openbpu4_xrt.xo"
    reject "$here/run.sh" implement "$arm" spread
done
tclsh "$here/test.tcl"
