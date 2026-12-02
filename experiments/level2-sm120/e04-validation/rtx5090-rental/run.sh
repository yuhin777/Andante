#!/usr/bin/env bash
# Run from an extracted kit on Linux x86-64.
set -euo pipefail
kit=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$kit"
mode=measurement
case "${1:-}" in
    "") ;;
    --check) mode=check ;;
    --smoke-5080) mode=smoke ;;
    *) echo "Usage: bash run.sh [--check | --smoke-5080]" >&2; exit 2 ;;
esac
[[ $# -le 1 && $(uname -sm) == "Linux x86_64" ]] || exit 2
sha256sum --quiet -c SHA256SUMS
if [[ -d /usr/local/cuda-13.2/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

find_tool() {
    local name=$1 override=$2 path
    if [[ -n "$override" ]]; then
        command -v "$override" && return
    else
        command -v "$name" && return
        for path in /usr/local/cuda*/bin/"$name" /opt/nvidia/nsight-*/20*/"$name" \
                    /opt/nvidia/nsight-*/20*/bin/"$name" /opt/nvidia/nsight-*/20*/target-linux-x64/"$name" \
                    /opt/nvidia/nsight-*/20*/host/target-linux-x64/"$name"; do
            if [[ -x "$path" ]]; then echo "$path"; return; fi
        done
    fi
    echo "Missing $name. Install the NVIDIA profiler or set its absolute path using ${name^^}." >&2
    return 1
}
NSYS=$(find_tool nsys "${NSYS:-}")
NCU=$(find_tool ncu "${NCU:-}")
export NSYS NCU
mkdir -p results
out=$(mktemp -d "$kit/results/${mode}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Result directory: %s\n' "$out"
python3 device.py "$mode" > "$out/device.json"
cat "$out/device.json"
gpu_uuid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["uuid"])' "$out/device.json")
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
nvidia-smi -i "$gpu_uuid" -q > "$out/nvidia-smi.txt"
"$NCU" --version > "$out/ncu-version.txt"
"$NSYS" --version > "$out/nsys-version.txt"
if [[ "$mode" == check ]]; then
    "$NCU" --clock-control none --cache-control none --launch-count 1 \
        --metrics sm__cycles_elapsed.avg --csv --page raw --print-units base \
        --log-file "$out/counter.csv" "$kit/payload/gemm/m3072_n16_k1024/launchers/harness_13_2" \
        >"$out/probe.log" 2>&1 || { cat "$out/probe.log" "$out/counter.csv" >&2; exit 1; }
    python3 - "$out/counter.csv" <<'PYCODE'
import csv, sys
with open(sys.argv[1]) as f:
    rows = csv.DictReader(line for line in f if line.startswith('"'))
    counts = [float(r["sm__cycles_elapsed.avg"].replace(",", "")) for r in rows if r["ID"].isdigit()]
if len(counts) != 1 or counts[0] <= 0:
    raise SystemExit("NCU did not return a positive hardware cycle count. See counter.csv.")
print("Counter access verified on one kernel:", counts[0], "SM cycles.")
PYCODE
    exit 0
fi

mkdir "$out/gemm" "$out/e4"
status=0
TZ=UTC nvidia-smi -i "$gpu_uuid" --query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu \
    --format=csv -lms 100 > "$out/clocks.csv" 2>"$out/clocks.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
bash "$kit/run-gemm.sh" "$out/gemm" >"$out/gemm.log" 2>&1 || status=1
tail -n 4 "$out/gemm.log"
bash "$kit/run-e4.sh" "$out/e4" >"$out/e4.log" 2>&1 || status=1
tail -n 4 "$out/e4.log"
if [[ $status == 0 ]]; then
    python3 "$kit/report.py" "$out" "$mode" || status=1
fi
if [[ $status == 0 ]]; then echo PASS >"$out/STATUS"; else echo PARTIAL >"$out/STATUS"; fi
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap - EXIT
archive="$out.tar.gz"
tar -C "$(dirname "$out")" -czf "$archive" "$(basename "$out")"
echo "Result archive: $archive"
if [[ $status != 0 ]]; then echo "Incomplete measurement. See logs inside the result archive." >&2; fi
exit "$status"
