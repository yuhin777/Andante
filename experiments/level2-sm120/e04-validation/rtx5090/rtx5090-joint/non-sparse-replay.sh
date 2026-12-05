#!/usr/bin/env bash
# Replay the released E5 Decode post-attention RMSNorm in its original launch context.
set -eo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 SIM PRESET DECODE_CAPTURE NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
sim=$(realpath "$1")
preset=$(realpath "$2")
capture=$(realpath "$3")
out=$(realpath -m "$4")
entry=_llama3_layer_rmsnorm_tile_launch5
exe="$capture/launchers/$entry"
mkdir "$out"
cd "$sim"
source setup_environment >"$out/environment.log"
cd "$out"
export OMP_NUM_THREADS=1
unset ANDANTE_PRODUCER ANDANTE_GROUPS E4_GCC_LAUNCH PHASE_TRACE
cp -L "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
# The E5 runner sets all three simulator domains to the paper's locked SM rate.
sed -i 's/^-gpgpu_clock_domains .*/-gpgpu_clock_domains 1800:1800:1800:14001/' gpgpusim.config
grep -qx -- '-gpgpu_clock_domains 1800:1800:1800:14001' gpgpusim.config
ldd "$exe" > runtime.txt
lib=$(awk '$1=="libcudart.so.12" {print $3}' runtime.txt)
[[ "$lib" == "$sim/lib/"* ]]
sha256sum "$exe" "$lib" "$capture/launchers/${entry}_kernel."{fatbin,ptx,cubin} "$capture/data/$entry"*.bin *.config *.icnt *.rules > identity.sha256
date -u +%FT%TZ > begin.utc
/usr/bin/time -f '%e' -o wall.txt timeout -k 3 597 "$exe" > simulation.log 2>&1
date -u +%FT%TZ > end.utc
grep -F 'Validation PASSED for arg[2]: all 1048576 elements match' simulation.log > result.txt
grep -E '^kernel_name|^gpu_tot_sim_cycle =|^gpu_kernel_sim_cycle\[|^gpu_tot_issued_cta =' simulation.log >> result.txt
gzip -f simulation.log
