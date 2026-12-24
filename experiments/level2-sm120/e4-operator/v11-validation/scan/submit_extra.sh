#!/usr/bin/env bash
set -euo pipefail
python3 -B extra.py stage
(cd stage && bash submit.sh test)
mv stage/output stage/brief .
