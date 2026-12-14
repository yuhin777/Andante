#!/usr/bin/env bash
# A new directory holds both hardware builds, the programs and the evidence.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
base=${1:?usage: run.sh NEW_DIRECTORY [full|index|all]}
scope=${2:-all}
[[ $scope == full || $scope == index || $scope == all ]]
mkdir "$base"
base=$(cd "$base" && pwd)
out=$base/out
mkdir "$out"
cd "$root"
export JOBS=${JOBS:-8} WORKERS=${WORKERS:-2} OPT_TOPK=${OPT_TOPK:-1} OPT_PACK=${OPT_PACK:-1}
export SINK_ONLY=0 TIES=0
[[ $JOBS =~ ^[1-9][0-9]*$ ]]
{
    date -u
    uname -a
    verilator --version
    "${CROSS_COMPILE:-riscv64-unknown-elf-}gcc" --version
    "${CXX:-c++}" --version
    echo "WORKERS=$WORKERS OPT_PACK=$OPT_PACK OPT_TOPK=$OPT_TOPK JOBS=$JOBS SCOPE=$scope"
} >"$out/environment"
for i in 0 1; do
    "$here/sim.sh" "$base/build" "$i" >"$base/build-$i.log" 2>&1 || {
        tail -30 "$base/build-$i.log" >&2
        exit 1
    }
    echo "Compiled XRT with ENABLE_FOLD=$i"
done
sha256sum "$base/build"/{VortexFPU.sv,obj?/Vtb_folded} >"$out/design.sha256"
mapfile -t sources <rtl/openbpu4/baseline/files.f
sha256sum "${sources[@]}" rtl/openbpu4/baseline/files.f \
    "$here"/{*.S,*.cpp,*.sv,*.h,*.sh,report.py} "$here"/../{short/scan.S,csa/topk.S,csa/kernel.ld,csa/attention_ref.h,csa/attention.h,csa/stable_exp.h} \
    >"$out/source.sha256"
# Order long cases first when there are fewer slots than cases.
for slice in full index; do
    if [[ $scope != all && $slice != "$scope" ]]; then continue; fi
    flags=()
    modes=(single native idle serial mixed)
    if [[ $slice == index ]]; then flags=(--index-only); modes=(native serial); fi
    for length in 49152 24576; do
        name=$length-$slice
        input=$base/$name
        "$here/build.sh" "$input" "$length" "${flags[@]}"
        if [[ $slice == index && $scope == all ]]; then
            cmp "$input/input.bin" "$base/$length-full/input.bin"
        fi
        (cd "$input" && sha256sum input.bin fixture */code.bin) >"$out/$name.sha256"
        mkdir "$out/$name"
        (cd "$input" && tar -czf "$out/$name/programs.tgz" */{code.bin,kernel.nm,kernel.dump})
        for mode in "${modes[@]}"; do
            echo "$length $slice $mode" >>"$out/cases"
        done
    done
done
export base out
run_one() {
    set -euo pipefail
    local length=$1 slice=$2 mode=$3 cfg=1 action=check
    local input=$base/$length-$slice dir=$out/$length-$slice/$mode
    if [[ $mode == single || $mode == native ]]; then cfg=0; fi
    if [[ $slice == index ]]; then action=index; fi
    local sim=$base/build/obj$cfg/Vtb_folded
    "$sim" "$input" "$dir" "$mode" "$slice" 30000000 >"$dir.log" 2>"$dir.err"
    "$input/fixture" "$action" "$dir" "$length" "$mode" >"$dir.check" 2>>"$dir.err"
    grep "^PASS $mode $length " "$dir.check"
    # Preserve raw observations by default. The lighter option still hashes
    # each full dump and retains all non-dot traces after verification.
    (cd "$dir" && sha256sum *.bin >samples.sha256)
    if [[ ${KEEP_RAW:-1} == 0 ]]; then rm "$dir"/{output,dots0,dots1}.bin; fi
    gzip -1 "$dir"/*.bin
    echo "$length $slice $(tail -1 "$dir.log")"
}
export -f run_one
xargs -n3 -P "$JOBS" bash -c 'run_one "$@"' _ <"$out/cases"
python3 "$here/report.py" "$out"
