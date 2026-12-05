#!/usr/bin/env bash
# Run only one released Table VIII prefill kernel and validate its captured output.
set -eo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: $0 SIM PRESET CAPTURE {rmsnorm|gqa} NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
sim=$(realpath "$1")
preset=$(realpath "$2")
capture=$(realpath "$3")
case "$4" in
    rmsnorm) entry=_llama3_layer_rmsnorm_tile_launch1 ;;
    gqa) entry=_llama3_gqa_attn_fwd_qkv_tiled_launch3 ;;
    *) exit 2 ;;
esac
out=$(realpath -m "$5")
exe="$capture/launchers/$entry"
mkdir "$out"
cd "$sim"
source setup_environment >/dev/null
cd "$out"
export OMP_NUM_THREADS=1
unset ANDANTE_PRODUCER ANDANTE_GROUPS E4_GCC_LAUNCH PHASE_TRACE
cp -L "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
ldd "$exe" > runtime.txt
lib=$(awk '$1=="libcudart.so.12" {print $3}' runtime.txt)
[[ "$lib" == "$sim/lib/"* ]]
sha256sum "$exe" "$lib" "$capture/launchers/${entry}_kernel."{fatbin,ptx,cubin} "$capture/data/$entry"*.bin *.config *.icnt *.rules > identity.sha256
/usr/bin/time -f '%e' -o wall.txt timeout -k 3 597 "$exe" > simulation.log 2>&1
grep -E 'Validation PASSED for arg\[[0-9]+\]: all 1048576 elements match' simulation.log > result.txt
grep -E '^kernel_name|^gpu_tot_sim_cycle =|^gpu_kernel_sim_cycle\[|^gpu_tot_issued_cta =' simulation.log >> result.txt
gzip -2c simulation.log > simulation.log.gz
