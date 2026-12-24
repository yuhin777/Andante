#!/usr/bin/env bash
# One fresh Verilator process and a freshly loaded prepared image per schedule.
set -euo pipefail
out=$(realpath "$1")
mode=$2
case "$mode" in
    native) arm=0; ref=$out/input;;
    serial|mixed) arm=1; ref=$out/folded;;
    *) exit 2;;
esac
unset OB4_SCHEDULE_TRACE
ev=$out/evidence
mkdir -p "$ev"
raw=$out/$mode
test ! -e "$raw"
if compgen -G "$ev/$mode.*" >/dev/null; then
    echo "Refusing to replace existing $mode receipts" >&2
    exit 1
fi
set -C
trap 'echo "$?" >"$ev/$mode.exit"' EXIT
date -u >"$ev/$mode.time"
read -r family model history batch heads <"$out/shape"
deadline=500000000
if ((history > 524288)); then deadline=$((4000000000 * batch)); fi
"$out/host$arm" "$out/input" "$raw" "$mode" full "$deadline" >"$ev/$mode.log" 2>"$ev/$mode.err"
date -u >>"$ev/$mode.time"
(cd "$raw";sha256sum *.bin >"$ev/$mode.sha256")
"$ref/fixture" check "$ref" "$raw" "$mode" >"$ev/$mode.check" 2>&1
grep -q PASS "$ev/$mode.check"
(cd "$out/input";sha256sum --strict --quiet -c "$out/input.sha256")
grep '^TOTAL ' "$ev/$mode.log"
