#!/usr/bin/env bash
set -euo pipefail
family=$1 model=$2 history=$3 batch=$4 heads=$5
dst=$(realpath -m "$6")
s=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$dst"
input=$dst/input
export OB4_BOARD=0 PYTHONDONTWRITEBYTECODE=1 CSA_VARIANT=rb
unset TOKEN_SCORES OB4_SCHEDULE_TRACE FIXTURE_ONLY
bash "$s/$family/build.sh" "$input" "$model" "$history" "$batch" "$heads"
bash "$s/one/$family/build.sh" "$input"
echo "$family $model $history $batch $heads" > "$dst/shape"
(cd "$input";sha256sum input.bin layout.h */code.bin */main.bin */kernel.nm > "$dst/input.sha256")
