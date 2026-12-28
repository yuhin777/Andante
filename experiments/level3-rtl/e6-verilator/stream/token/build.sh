#!/usr/bin/env bash
# Build private BF16 replay inputs for the common stream driver.
set -euo pipefail
exec python3 -B "$(dirname "$0")/build.py" "$@"
