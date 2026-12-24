#!/bin/bash
# Extra diagnostic on the 5080. Copy only the registered solo state and executables.
set -eu -o pipefail
out="$PWD/out"
mkdir "$out"
monitor=""
finish() {
    rc=$?
    if [ -n "$monitor" ];then kill "$monitor" || true;wait "$monitor" || true;fi
    echo "$rc" > "$out/exit"
    (cd "$out" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
    exit 0
}
trap finish EXIT
cd src
ln -s "$MAPS" maps
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,power.draw --format=csv -lms 100 > "$out/monitor.csv" &
monitor=$!
for phase in pre measured post; do
    d="$out/$phase"
    mkdir "$d"
    cp "$ORIGIN/"{host.so,solo,plan.csv,solo.csv,cut.json,device.json,predictions.csv,kimi_50.json,kimi_90.json,mistral_50.json,mistral_90.json} "$d/"
    date -u >> "$out/$phase.utc"
    if [[ "$phase" = measured ]]; then
        /opt/nvidia/nsight-compute/2026.2.1/ncu --replay-mode app-range --cache-control none \
           --clock-control none --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sectors_op_read_lookup_hit.sum \
           --csv --page raw --log-file "$d/counters.csv" python -B -u hybrid.py "$d" 84 profile
    else
        python -B -u hybrid.py "$d" 84 profile
    fi
    date -u >> "$out/$phase.utc"
done
