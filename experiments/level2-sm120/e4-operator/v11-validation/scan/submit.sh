#!/usr/bin/env bash
# Preserve the acquisition even when postprocessing fails. Local processing
# rechecks all output from the raw archive independently.
set -euo pipefail
bash run.sh "$1"
mkdir brief
if python3 -B reduce.py output temp-summary > brief/reduce.log 2>&1; then
  cp temp-summary/scan.csv temp-summary/observed_sources.csv temp-summary/profile_sources.csv brief/
  (cd brief && sha256sum *.csv > SHA256)
else
  echo "Reduction failed, inspect raw archive" >&2
fi
