#!/usr/bin/env bash
# Reuse the matrix-fix one-SM harness and keep the files used by verify.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?FlashGPU-Sim checkout}")
preset=$(realpath "${2:?RTX 5080 preset directory}")
bin=$(realpath "${3:?directory containing bw0, bw1, bw2}")
mkdir "${4:?fresh output directory}"
out=$(realpath "$4")
grep -Fxq -- '-gpgpu_shmem_scalar_load_bytes_per_cycle 64' "$preset/gpgpusim.config"

for mode in preset-loads matrix-only; do
    stage=$out/$mode
    mkdir -p "$stage/micro"
    loops=(4 16)
    if [[ $mode == preset-loads ]]; then loops+=(128 256); fi
    workers=()
    for op in 0 1 2; do
        (
            for count in "${loops[@]}"; do
                name="bw$op-128-$count"
                bash "$here/../matrix-fix/run-bandwidth.sh" "$sim" "$preset" "$bin/bw$op" \
                    128 "$count" "$stage/micro/$name" "$mode" >"$stage/$name.driver" 2>&1
            done
        ) &
        workers+=("$!")
    done
    failed=0
    for worker in "${workers[@]}"; do wait "$worker" || failed=1; done
    if (( failed )); then echo "See $stage/*.driver for failed probes" >&2; exit 1; fi
    (cd "$stage" && tar czf "$out/$mode.tar.gz" micro/*/{simulation.log,gpgpu_inst_stats.txt,*.ptx,gpgpusim.config,identity.txt})
done
