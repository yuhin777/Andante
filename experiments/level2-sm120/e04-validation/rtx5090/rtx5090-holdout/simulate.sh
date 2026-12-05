#!/usr/bin/env bash
# Run one fresh CPU simulation with the archived PR #26 portable bundle.
set -euo pipefail
if [[ $# -lt 8 || $# -gt 9 ]]; then
    echo "Usage: $0 BUNDLE CAPTURE CANDIDATE_CONFIG CONFIG_SHA ROWS CPU_LIST THREADS OUTPUT [FIXTURE_SHA]" >&2
    exit 2
fi
bundle=$(realpath "$1")
capture=$(realpath "$2")
config=$(realpath "$3")
config_sha=$4
rows=$5
cpu_list=$6
threads=$7
out=$(realpath -m "$8")
fixture_sha=${9:-1525ea46e4ad7d1b5c319a2e9a68ad80ff228c6c704580cd3cd0e521e4e0eef6}
mkdir "$out"
cd "$bundle"
sha256sum -c SHA256SUMS > "$out/bundle-check.txt"
sha256sum -c tools.sha256 > "$out/tool-check.txt"
cd "$out"
cp "$bundle"/config/{config_ampere_islip.icnt,sass_primary_hints.rules} .
cp "$config" gpgpusim.config
echo "$config_sha  gpgpusim.config" | sha256sum -c -
echo "$fixture_sha  manifest.json" |
    (cd "$capture" && sha256sum -c -)
python3 - "$capture" "$rows" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

cap = Path(sys.argv[1])
manifest = json.loads((cap / "manifest.json").read_text())
if f"q{sys.argv[2]}" not in manifest["native_references"]:
    raise ValueError(f"No sealed reference for prefix {sys.argv[2]}")
for name, tensor in manifest["tensors"].items():
    raw = (cap / f"{name}.bin").read_bytes()
    if len(raw) != tensor["bytes"] or hashlib.sha256(raw).hexdigest() != tensor["sha256"]:
        raise ValueError(f"Fixture tensor mismatch for {name}")
PY
sha256sum gpgpusim.config config_ampere_islip.icnt sass_primary_hints.rules > preset.sha256
export GPGPUSIM_ROOT="$bundle" GPGPUSIM_CONFIG=gcc-13.3.0/cuda-13020/release
export CUDA_INSTALL_PATH="$bundle/toolkit"
export CUDA_VERSION_NUMBER=13020 PTXAS_CUDA_INSTALL_PATH="$CUDA_INSTALL_PATH"
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1
export PTX_SIM_KERNELFILE=_1.ptx PTX_SIM_USE_PTX_FILE=1.ptx CUOBJDUMP_SIM_FILE=jj
export OMP_NUM_THREADS="$threads" OMP_PLACES=threads OMP_PROC_BIND=true
unset LD_PRELOAD ANDANTE_GROUPS ANDANTE_PRODUCER E4_GCC_LAUNCH PHASE_TRACE
export ANDANTE_PORTABLE_APP="$bundle/attention_row"
loader=("$bundle/lib/ld-linux-x86-64.so.2" --library-path "$bundle/lib")
"${loader[@]}" --list "$ANDANTE_PORTABLE_APP" > runtime.txt
date -u +%FT%TZ > start-utc.txt
timeout_seconds=2090
if [[ "$rows" == 1 ]]; then
    timeout_seconds=590
fi
timeout -k 10 "$timeout_seconds" taskset -c "$cpu_list" "${loader[@]}" --preload "$bundle/self.so" \
    "$ANDANTE_PORTABLE_APP" "$capture" "$rows" > simulation.log 2>&1
date -u +%FT%TZ > end-utc.txt
grep -E '^gpu_kernel_sim_cycle|^gpu_tot_issued_cta|^First .*BF16 elements|^PASS all 64 heads' \
    simulation.log > result.txt
grep -qx "gpu_tot_issued_cta = $((2*rows))" result.txt
grep -q 'outside_tolerance=0' result.txt
if [[ "$rows" == 1 ]]; then
    grep -qx "PASS all 64 heads of the first query" result.txt
else
    grep -qx "PASS all 64 heads of each of the first $rows queries" result.txt
fi
sha256sum bf16.bin lse.bin > outputs.sha256
