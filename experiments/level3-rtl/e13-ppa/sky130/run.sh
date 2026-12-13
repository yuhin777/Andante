#!/usr/bin/env bash
# Use a separate checkout or build directory per invocation.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
here=experiments/level3-rtl/e13-ppa/sky130
export OB4_BUILD=$PWD/build
target=${1:?expected native, folded, engine, control or dot}
out=reports/$target
mkdir -p "$out"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
case "$target" in
    native|folded|engine)
        options=()
        if [[ ${PACKED:-0} == 1 ]]; then options+=(--packed); fi
        python3 "$here/../memory/bind.py" --out build/bound "${options[@]}"
        ;;
    control|dot) ;;
    *) exit 2 ;;
esac
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
echo "$image" | tee "$out/image"
cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
exec docker run --rm --network none --cpuset-cpus "$cpus" -u "$(id -u):$(id -g)" \
    -v "$PWD:/design" -w /design --entrypoint /bin/bash \
    -e MAP_ONLY="${MAP_ONLY:-0}" -e EMIT_LAYOUT="${EMIT_LAYOUT:-0}" \
    -e MAP_MUX4="${MAP_MUX4:-0}" -e PERIOD_NS="${PERIOD_NS:-100}" "$image" "$here/map.sh" "$target"
