#!/usr/bin/env bash
# Reuse a completed 24 Ki CSA pair built with this host. Never edit the pair.
set -euo pipefail
if [[ $# != 2 ]]; then echo "Usage: native_controls.sh PAIRED_REPLAY NEW_DIRECTORY" >&2; exit 2; fi
case ${CSA_HISTOGRAM:-scalar} in
    scalar|unroll4) ;;
    *) echo "Unknown CSA_HISTOGRAM" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
pair=$(cd "$1" && pwd)
ev=$pair/evidence
mkdir "$2"
out=$(cd "$2" && pwd)/evidence
mkdir "$out"
export PYTHONDONTWRITEBYTECODE=1
# Fail closed on stale hosts or an accidentally changed service.
setting() { tail -1 "$ev/environment" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
[[ $(setting HISTORY) == 24576 && $(setting DOTS3) == 0 && $(setting AXI_SLOT_PS) == 5000 ]]
export HEAD_BATCHES CSA_SCHEDULE OB4_CORE_PS
HEAD_BATCHES=$(setting HEAD_BATCHES)
CSA_SCHEDULE=$(setting CSA_SCHEDULE)
OB4_CORE_PS=$(setting OB4_CORE_PS)
[[ $HEAD_BATCHES == 2 || $HEAD_BATCHES == 4 ]]
[[ $CSA_SCHEDULE == combined && $(setting RF_ADDR_BITS) == 7 && $(setting F_WORD_BITS) == 32 ]]
cd "$here/../../.."
{
    sha256sum -c "$ev/source.sha256" "$ev/fpu.sha256" "$ev/native.sha256" "$ev/mixed.sha256"
    (cd "$pair/input"; sha256sum -c "$ev/inputs.sha256")
    for file in openbpu4/sim/{sim.cpp,local_scores.h,toggles.h,fixture.cpp,absolute_service.h} \
                openbpu4/kernels/csa/{assemble.sh,main.S,layout.h} \
                openbpu4/kernels/common/{topk.S,producer.S,build-images.sh,kernel.ld} \
                openbpu4/test/kernel/{check_issuer,check_schedule}.py; do
        grep -q "^$(sha256sum "$file" | cut -d' ' -f1) " "$ev/source.sha256"
    done
    for cfg in 0 1; do
        mode=native
        if ((cfg)); then mode=mixed; fi
        printf '%s  %s\n' "$(cut -d' ' -f1 "$ev/$mode.sha256")" "$pair/build/obj$cfg/Vtb_v2" | sha256sum -c -
    done
} > "$out/admission.log"
cp "$ev/environment" "$ev/programs.tgz" "$ev/source.sha256" "$out/"
cp "$ev/inputs.sha256" "$out/original-inputs.sha256"
echo "CSA_SCORES=smem CSA_HISTOGRAM=${CSA_HISTOGRAM:-scalar}" > "$out/controls"
input=$out/../resident-input
CSA_SCORES=smem bash openbpu4/kernels/csa/assemble.sh "$input" 24576 "$HEAD_BATCHES"
cp "$pair/input/input.bin" "$input/"
for f in "$input"/*/main.bin; do cmp "$f" "$pair/input/nativeA/main.bin"; done
for f in "$input"/{scanA,scanB,attendA,attendB,mixed}/code.bin; do cmp "$f" "$pair/input/${f#"$input"/}"; done
python3 -B openbpu4/test/kernel/check_schedule.py "$input" "$HEAD_BATCHES" > "$out/issuer.log"
(cd "$input"; sha256sum input.bin */code.bin */main.bin > "$out/resident-inputs.sha256"
 tar -czf "$out/resident-programs.tgz" */{code.bin,kernel.nm,kernel.dump} */main.bin)
run_control() {
    local mode=$1 cfg=$2 images=$3 raw="$out/../raw-$1"
    "$pair/build/obj$cfg/Vtb_v2" "$images" "$raw" "$mode" full 80000000 \
        > "$out/$mode.log" 2> "$out/$mode.err"
    (cd "$raw"; sha256sum *.bin > samples.sha256)
    "$pair/input/fixture" check "$raw" 24576 "$mode" > "$out/$mode.check" 2>&1
    gzip -1 "$raw/activity.tsv"
    if [[ -f $raw/schedule.txt ]]; then gzip -1c "$raw/schedule.txt" > "$out/$mode.txt.gz"; fi
    python3 -B "$here/retain.py" "$raw" "$pair/input" 24576 "$out/$mode"
}
run_control idle 1 "$pair/input"
run_control resident 0 "$input"
run_control resident_idle 1 "$input"
python3 -B "$here/native_controls.py" "$ev" "$out" > "$out/../controls.json"
