#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p diagnostics
if [[ "${SKIP_NCU:-0}" == "1" ]]; then
  printf '%s\n' "SKIP_NCU=1: skipped Nsight Compute counter collection (unprivileged container ERR_NVGPUCTRPERM)" >diagnostics/ncu-status.txt
  exit 0
fi
ncu=${NCU:-ncu}
"$ncu" --version >diagnostics/tool.txt
metrics=$(python counter_extract.py)
"$ncu" --profile-from-start off --replay-mode kernel --cache-control none --clock-control none \
  --metrics "$metrics" -f -o diagnostics/stress python -u profile_stress.py
"$ncu" --import diagnostics/stress.ncu-rep --csv --page raw --print-units base >diagnostics/ncu-raw.csv
python counter_extract.py diagnostics
gzip -c diagnostics/ncu-raw.csv > diagnostics/ncu-raw.csv.gz
sha256sum diagnostics/stress.ncu-rep build/stress.so > diagnostics/binary.sha256
