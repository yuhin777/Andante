#!/usr/bin/env bash
# Build a private, pinned OpenBPU3 checkout. Only its FPU fixes are needed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
out=${OB4_BUILD:-$repo/build/openbpu4-baseline}
mkdir -p "$out"
out=$(cd "$out" && pwd)
src=$out/nutcore
revision=ac278aba83030a5e9eae072d4fb351a00e04ce37
if [[ ! -d "$src/.git" ]]; then
    git clone --no-checkout "${OPENBPU3_URL:-https://gitee.com/OpenBPU/OpenBPU3-SM.git}" "$src"
    git -C "$src" checkout --detach "$revision"
fi
cd "$src"
[[ $(git rev-parse HEAD) == "$revision" ]] || { echo "Unexpected NutCore revision in $src" >&2; exit 1; }
if [[ -n ${DIFFTEST_URL:-} ]]; then
    git -c protocol.file.allow=always -c "submodule.difftest.url=$DIFFTEST_URL" submodule update --init difftest
else
    git submodule update --init difftest
fi
patch=(--include='src/main/scala/nutcore/backend/fu/fpu/*' "$here/../openbpu3.patch")
if ! git apply -R --check "${patch[@]}" 2>/dev/null; then
    git apply --check "${patch[@]}"
    git apply "${patch[@]}"
fi
cp "$here/OpenBPU4Float.scala" src/main/scala/top/
"${MILL:-mill}" -i chiselModule.runMain top.GenerateOpenBPU4Float "$out"
test -s "$out/OpenBPU4Float.v"
