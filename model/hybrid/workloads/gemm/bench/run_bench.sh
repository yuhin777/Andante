#!/bin/bash
# Build for sm_120, confirm the binary contains that cubin, then time.
# The SM clock is sampled with nvidia-smi while the benchmark runs, because
# cudaDeviceProp.clockRate reports the static clock and not the clock the
# kernels actually ran at. CUPTI is not available on the measurement host.
set -euo pipefail
cd "$(dirname "$0")"

make
cuobjdump --list-elf bench_gemm | grep -q 'sm_120' || {
    echo "bench_gemm does not contain an sm_120 cubin" >&2
    exit 1
}

clocks=$(mktemp)
nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits -lms 200 >"$clocks" &
sampler=$!
cleanup() { kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; rm -f "$clocks"; }
trap cleanup EXIT

./bench_gemm "${1:-measurements.json}"

kill "$sampler" 2>/dev/null || true
wait "$sampler" 2>/dev/null || true
trap - EXIT
sort -n "$clocks" | awk 'NF { a[++n] = $1 } END {
    if (n == 0) exit 1
    print "sampled_sm_clock_mhz min " a[1] " median " a[int(n/2)+1] " max " a[n] " samples " n
}'
rm -f "$clocks"
