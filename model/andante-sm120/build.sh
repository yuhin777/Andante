#!/usr/bin/env bash
# Preserve the publication baseline and layer the SM extension on a fresh copy.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../rtx5090"
if [[ $# != 1 ]]; then
    echo "Usage: model/build.sh andante-sm120 NEW_DIRECTORY" >&2
    exit 2
fi
mkdir -- "$1"
out=$(cd -- "$1" && pwd -P)
trap 'rc=$?; if (( rc != 0 )); then cd /; rm -rf -- "$out"; fi; exit "$rc"' EXIT
archive=()
if [[ -n ${FLASHGPU_ARTIFACT:-} ]]; then archive=(--archive "$FLASHGPU_ARTIFACT"); fi
python3 "$base/release-source.py" "$out/simulator" "${archive[@]}" | tee "$out/artifact.txt"
cd "$out/simulator"
git init -q
git -c core.autocrlf=false add -f .
GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
    git -c core.hooksPath=/dev/null -c user.name=FlashGPU-Sim -c user.email=artifact@localhost \
    -c commit.gpgsign=false commit -qm 'Import FlashGPU-Sim from Zenodo record 21537301'
for manifest in "$base"/{release,timing}.series; do
    while IFS= read -r patch; do
        git apply "$base/patches/$patch"
        (cd "$base/patches" && sha256sum "$patch") >> "$out/patches.sha256"
    done < "$manifest"
done
git apply "$here/runtime.patch"
(cd "$here" && sha256sum runtime.patch) >> "$out/patches.sha256"
mkdir src/gpgpu-sim/andante
cp "$here"/*.h src/gpgpu-sim/andante/
cp "$here/runtime.cc" src/gpgpu-sim/andante.cc
cp "$here/manifest.py" libcuda/
find configs libcuda src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$out/sources.sha256"
bash "$base/stage.sh" sparse-5090 "$out/sparse-5090" "$PWD"
source setup_environment
make -j"${JOBS:-8}"
lib="lib/$GPGPUSIM_CONFIG"
cp libcuda/manifest.py "$lib/"
sha256sum "$lib/libcudart.so" | tee "$out/runtime.sha256"
sha256sum "$lib"/{native_k64_schedule,manifest}.py > "$out/runtime-tools.sha256"
