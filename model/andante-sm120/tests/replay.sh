#!/usr/bin/env bash
# Build a simulator-only control image and run it with the exact staged runtime.
set -eo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 BUILD NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd -- "$1" && pwd -P)
mkdir -- "$2"
out=$(cd -- "$2" && pwd -P)
cd "$build/simulator"
source setup_environment
sha256sum -c "$build/runtime.sha256" "$build/runtime-tools.sha256"
cd "$out"
nvcc -std=c++17 -O3 -cudart shared -gencode arch=compute_120a,code=sm_120a \
    -gencode arch=compute_120a,code=compute_120a "$here/replay.cu" -o probe
ldd probe | grep -F "$build/simulator/lib/$GPGPUSIM_CONFIG/libcudart.so"
echo '[[[0,4294967295,0]],[[1,4294967295,0]],[[0,0,3]]]' > single.json
echo '[[[0,1,1],[0,0,2]],[[1,1,1],[1,0,2]],[[0,0,3],[0,0,3]]]' > pair.json
for mode in single pair; do
    panels=2
    if [[ $mode == single ]]; then panels=1; fi
    python3 "$here/../manifest.py" create probe andante_probe "$mode.manifest" \
        --schedule "$mode.json" --panels "$panels"
done
ulimit -c 0
for test in single pair reject fault missing divergent stale; do
    cp -R "$build/sparse-5090" "$out/$test"
    cd "$out/$test"
    export ANDANTE_MANIFEST="$out/pair.manifest"
    if [[ $test == single ]]; then export ANDANTE_MANIFEST="$out/single.manifest"; fi
    if [[ $test == missing || $test == divergent ]]; then
        if "$out/probe" "$test" > replay.log 2>&1; then exit 1; fi
        if [[ $test == missing ]]; then
            grep -q 'Malformed wave participation' replay.log
        else
            grep -q 'Divergent sync generation' replay.log
        fi
        echo "Malformed participation rejected ($test)"
    elif [[ $test == stale ]]; then
        sed 's/"offset": [0-9]*/"offset": 0/' "$ANDANTE_MANIFEST" > stale.json
        export ANDANTE_MANIFEST="$PWD/stale.json"
        if "$out/probe" pair > replay.log 2>&1; then exit 1; fi
        grep -q 'Stale Andante marker manifest' replay.log
        echo 'Stale manifest rejected'
    else
        "$out/probe" "$test" > replay.log 2>&1 || { tail -30 replay.log; exit 1; }
        grep "Andante replay passed ($test)" replay.log
        case $test in
            single) [[ $(grep -c '^Andante scan ' replay.log) == 2 ]] ;;
            pair) [[ $(grep -c '^Andante scan ' replay.log) == 4 ]] ;;
            reject) ! grep -q '^Andante scan ' replay.log || exit 1 ;;
            fault) [[ $(grep -c '^Andante scan .*aborted=1' replay.log) == 2 ]] ;;
        esac
    fi
done
