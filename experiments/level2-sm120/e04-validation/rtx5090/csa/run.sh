#!/usr/bin/env bash
# Run the unmodified device images on the sparse-5090 profile.
set -eo pipefail
build=$(realpath "${1:?RTX 5090 build}")
modules=$(realpath "${2:?replay build}")
capture=$(realpath "${3:?capture}")
out=$(realpath -m "${4:?new run directory}")
prefix=${5:-2}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
cp -R "$build/sparse-5090/." "$out"
python3 "$here/../sparse/verify_capture.py" "$capture" >"$out/capture.json"
cmp "$out/capture.json" "$modules/capture-check.json"
cp "$modules/images.sha256" "$build/runtime.sha256" "$out/"
(cd "$modules" && sha256sum -c images.sha256) > "$out/images.log"
cd "$build/simulator"
source setup_environment > "$out/environment.log"
sha256sum -c "$build/runtime.sha256" "$build/runtime-tools.sha256" > "$out/runtime.log"
cd "$out"
ldd "$modules/replay" > ldd.txt
# Both SONAMEs resolve to one simulator DSO. ldd may list just the first.
if grep -q 'not found' ldd.txt; then exit 1; fi
mapfile -t libs < <(awk '/^[[:space:]]*libcuda(rt)?[.]so/ {print $3}' ldd.txt)
test "${#libs[@]}" -gt 0
for so in "${libs[@]}"; do
    test "$(realpath "$so")" = "$(realpath "$build/simulator/lib/$GPGPUSIM_CONFIG/libcudart.so")"
done
sha256sum "$build/simulator/lib/$GPGPUSIM_CONFIG/libcudart.so" "$modules/replay" \
    "$modules/observe.so" "$capture/manifest.json" *.config *.icnt *.rules > identity.sha256
export OMP_NUM_THREADS=${CSA_THREADS:-1}
rc=0
LD_PRELOAD="$modules/observe.so" "$modules/replay" "$capture" "$modules" "$prefix" >simulation.log 2>&1 || rc=$?
echo "$rc" >simulation.exit
exit "$rc"
