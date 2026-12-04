#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [integrated]" >&2
  exit 2
fi
mode=${1:-integrated}
case "$mode" in integrated) ;; *) echo "Usage: $0 [integrated]" >&2; exit 2 ;; esac
kit=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$kit/../.." && pwd)
revision=ac278aba83030a5e9eae072d4fb351a00e04ce37
build=${OPENBPU4_BUILD:-$repo/build/openbpu4}
mkdir -p "$build"
build=$(cd "$build" && pwd)
src="$build/$mode/src"
if [[ ! -d "$src/.git" ]]; then
  mkdir -p "$(dirname "$src")"
  git clone --no-checkout "${OPENBPU3_URL:-https://gitee.com/OpenBPU/OpenBPU3-SM.git}" "$src"
  git -C "$src" checkout --detach "$revision"
fi
cd "$src"
[[ $(git rev-parse HEAD) == "$revision" ]] || { echo "Unexpected OpenBPU3 revision in $src" >&2; exit 1; }
git submodule update --init --recursive
if ! git apply --reverse --check "$kit/openbpu3.patch" 2>/dev/null; then
  git apply --check "$kit/openbpu3.patch"
  git apply "$kit/openbpu3.patch"
fi
cp "$kit/OpenBPU4Main.scala" src/main/scala/top/
"${MILL:-mill}" -i chiselModule.runMain top.OpenBPU4Main "$mode" "$build/$mode/generated"
