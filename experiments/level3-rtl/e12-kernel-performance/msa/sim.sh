#!/usr/bin/env bash
# Build one cluster configuration and record its inputs with the executable.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/build.py" simulator "$@"
