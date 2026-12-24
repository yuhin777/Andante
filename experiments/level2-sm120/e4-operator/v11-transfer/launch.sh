#!/bin/bash
set -eu -o pipefail
exec python -B "$(dirname "$0")/driver.py" "$@"
