#!/usr/bin/env bash
# Extend a prepared stream/token fixture with the three single-command images.
set -euo pipefail
exec python3 -B "$(dirname "$0")/build.py" "$@"
