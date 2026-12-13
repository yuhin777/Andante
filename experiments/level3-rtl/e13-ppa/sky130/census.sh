#!/usr/bin/env bash
# Inventory the unmodified arrays before applying the memory bindings.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export OB4_BUILD=$PWD/build
out=reports/coarse
mkdir -p "$out"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
sha256sum build/VortexFPU.sv >"$out/fpu.sha256"
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
echo "$image" >"$out/image"
cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
tools=/OpenROAD-flow-scripts/tools/install/yosys
top=openbpu4_cluster_top
for fold in 0 1; do
    log=$out/coarse-$fold.log
    docker run --rm --cpuset-cpus "$cpus" --network none -u "$(id -u):$(id -g)" \
        -v "$PWD:/design" -w /design --entrypoint "$tools/bin/yosys" \
        "$image" -m "$tools/share/yosys/plugins/slang.so" -Q -p "
        read_slang --best-effort-hierarchy --top $top -G NUM_CORES=2 -G DOT_P=2 -G L2_BYTES=131072 -G ENABLE_FOLD=$fold -G ENABLE_IDX=0 -DSYNTHESIS build/VortexFPU.sv -f rtl/openbpu4/baseline/files.f;
        hierarchy -check -top $top; proc; opt -fast; check -assert; stat;
        synth -top $top -noshare -run begin:fine; check -assert; stat; dump t:\$mem_v2;" \
        >"$log" 2>&1 || { tail -50 "$log"; exit 1; }
    gzip -1 "$log"
done
