#!/usr/bin/env bash
# Reuse the seven-shape counter audit. Only the number of shapes changes.
set -eu -o pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$here/../v11-pressure"
sed -e 's/len(plan)==14 and len(by)==126 and len(pred)==252/len(plan)==8 and len(by)==72 and len(pred)==144/' \
    -e 's/len(counters)==112/len(counters)==64/' \
    -e '/^sys.path.insert/d' "$here/check.py" | python3 -B - "$1" "$2"
