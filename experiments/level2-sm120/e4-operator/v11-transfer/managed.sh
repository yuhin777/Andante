#!/bin/bash
# Optional managed-run adapter. Standalone deployments use launch.sh directly.
set -eu -o pipefail
if [[ ! -e maps ]]; then
    ln -s "$HOME/.local/share/remote-rtx5080/runs/v11-axmap-1224-a/artifacts/maps" maps
fi
if ! bash launch.sh "$@" --out out --expect-sms 84; then
    # Retain failed-worker evidence in managed archives. Never accept a failed exit.
    if [[ ! -d out ]]; then mkdir out; fi
    if [[ ! -f out/exit ]]; then echo 1 > out/exit; fi
fi
