#!/usr/bin/env bash
# Replay the frozen CPU attention oracle once for all three schedules.
set -euo pipefail
exec python3 -B "$(dirname "$0")/normalizer.py" "${1:?expected a case directory}" export
