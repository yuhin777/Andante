#!/usr/bin/env bash
# Only use on a reserved, idle U250 after reviewing the route and crossing reports.
set -euo pipefail
if (( $# != 6 )); then
    echo "Usage: SHARED_LOCK=FILE $0 MODE BOARD INPUT NEW_DIR BDF IMAGE_DIR" >&2
    exit 2
fi
mode=$1 board=$2 input=$3 out=$4 bdf=$5 image=$6
case "$mode" in
    native) arm=native;;
    mixed|serial) arm=andante;;
    *) echo "Invalid board mode" >&2; exit 2;;
esac
test ! -e "$out"
if [[ ${OB4_ONE:-0} == 1 ]]; then
    # An older host silently ignores OB4_ONE. Check the selected program
    # before touching the reserved device or trusting its timing evidence.
    plan=$("$board" "$mode" "$input" --check)
    printf '%s\n' "$plan"
    grep -Eq "^PLAN one_$mode rows=[0-9]+ ctas=[1-9][0-9]*$" <<<"$plan"
else
    "$board" "$mode" "$input" --check
fi
mkdir "$out"
exec 8<"${SHARED_LOCK:?Set the site lock for the reserved device}"
flock -n 8
xbutil examine --device "$bdf" --report platform >"$out/platform.txt"
grep -Fq xilinx_u250_gen3x16_xdma_shell_4_1 "$out/platform.txt"
grep -Fiq 12C8FAFB-0632-499D-B1C0-C6676271B8A6 "$out/platform.txt"
grep -Eq 'Mig Calibrated +: true' "$out/platform.txt"
check_image() (
    cd "$image"
    sha256sum openbpu4.xclbin image.json | cmp image.sha256 -
)
check_image
cp "$image/image.json" "$out/"
uuid=$(python3 - "$arm" "$out/image.json" "$(head -c64 "$image/image.sha256")" <<'PY'
import json, sys
from uuid import UUID
with open(sys.argv[2]) as f:
    image = json.load(f)
if (image["verified"] is not True or image["arm"] != sys.argv[1] or
        image["mhz"] != 40 or image["bank"] != 0 or
        image["interface"] != "a8880c2311a2a42b5fb76899d385acee" or
        image["sha256"] != sys.argv[3]):
    raise SystemExit("Incompatible U250 image")
print(UUID(image["uuid"]))
PY
)
"$board" "$mode" "$input" "$out/raw" "$bdf" "$image/openbpu4.xclbin" 2>&1 | tee "$out/board.log"
grep -iFq "image=$uuid " "$out/board.log"
grep -Eq "^PASS $mode complete (stream|paired) DDR image$" "$out/board.log"
check_image
sha256sum "$out/raw/output.bin" >"$out/output.sha256"
