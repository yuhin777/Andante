#!/usr/bin/env bash
# Called by tools/flashgpu-sim/build.sh after it sets the CUDA and build dependency paths.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
series=("$here/release.series")
timing=false
indexer=false
if [[ ${1:-} == --indexer ]]; then
    series+=("$here/timing.series" "$here/indexer.series")
    indexer=true
    timing=true
    shift
elif [[ ${1:-} == --csa ]]; then
    series+=("$here/csa.series" "$here/timing.series" "$here/csa-timing.series")
    timing=true
    shift
elif [[ ${1:-} == --timing || ${1:-} == --experimental-timing ]]; then
    series+=("$here/timing.series")
    timing=true
    shift
fi
if [[ $# != 1 ]]; then
    echo "Usage: tools/flashgpu-sim/build.sh {rtx5090|rtx5090-indexer|rtx5090-csa|release-forward} NEW_DIRECTORY" >&2
    exit 2
fi
# Reserve the requested name before installing cleanup so an existing build is untouched.
mkdir -- "$1"
out=$(cd -- "$1" && pwd -P)
trap 'rc=$?; if (( rc != 0 )); then cd /; rm -rf -- "$out"; fi; exit "$rc"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
archive=()
if [[ -n ${FLASHGPU_ARTIFACT:-} ]]; then archive=(--archive "$FLASHGPU_ARTIFACT"); fi
python3 "$here/release-source.py" "$out/simulator" "${archive[@]}" | tee "$out/artifact.txt"
cd "$out/simulator"
# The upstream build embeds its Git revision. Give the immutable ZIP source a stable local revision.
git init -q
git -c core.autocrlf=false add -f .
GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
    git -c core.hooksPath=/dev/null -c user.name=FlashGPU-Sim -c user.email=artifact@localhost \
    -c commit.gpgsign=false commit -qm 'Import FlashGPU-Sim from Zenodo record 21537301'
patchdir=$here/patches
for manifest in "${series[@]}"; do
    while IFS= read -r patch; do
        git apply "$patchdir/$patch"
        (cd "$patchdir" && sha256sum "$patch") >> "$out/patches.sha256"
    done < "$manifest"
done
if [[ $indexer == true ]]; then
    cp "$here"/indexer/{dma.h,scan.h,scan.cc} src/gpgpu-sim/
fi
find configs libcuda src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$out/sources.sha256"
for profile in paper-e3 paper-e5 sparse-5090; do
    bash "$here/stage.sh" "$profile" "$out/$profile" "$PWD"
done
source setup_environment
make -j"${JOBS:-8}"
sha256sum "lib/$GPGPUSIM_CONFIG/libcudart.so" | tee "$out/runtime.sha256"
if [[ $timing == false ]]; then exit 0; fi
cmp libcuda/native_k64_schedule.py "lib/$GPGPUSIM_CONFIG/native_k64_schedule.py"
sha256sum "lib/$GPGPUSIM_CONFIG/native_k64_schedule.py" > "$out/runtime-tools.sha256"
