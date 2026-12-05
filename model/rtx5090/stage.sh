#!/usr/bin/env bash
# Stage the complete simulator configuration for a measured board operating point.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
    paper-e3|paper-e5|sparse-5090)
        if [[ $# != 3 ]]; then
            echo "Usage: $0 {paper-e3|paper-e5|sparse-5090} NEW_DIRECTORY RELEASE_SIMULATOR" >&2
            exit 2
        fi
        src=$(cd "$3/configs/SM120_RTX5090" && pwd)
        # The release and integrated presets use different opcode rules and launch timing.
        stock=aa73dcc453c5d246bbcbc6c579219f6938e077bda3b8fa4931950265566432b1
        calibrated=cddcbddfbea98587658c4d27782ff013444b1766af032e2a4ed1f3e841623beb
        config=$(sha256sum "$src/gpgpusim.config")
        case "${config%% *}" in
            "$stock"|"$calibrated") ;;
            *) echo "Publication config SHA-256 mismatch" >&2; exit 2 ;;
        esac
        (cd "$src" && sha256sum --check --status <<'HASHES'
3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c  config_ampere_islip.icnt
cdb5a764dd0c5b2ef407dfbfd49bf5d6d391f760f23070a9c9efb766895f5549  sass_primary_hints.rules
HASHES
        ) || { echo "Publication preset SHA-256 mismatch" >&2; exit 2; }
        ;;
    *)
        if [[ $# != 2 ]]; then
            echo "Usage: $0 {nominal|matpool} NEW_DIRECTORY" >&2
            exit 2
        fi
        ;;
esac
case "$1" in
    paper-e3) clocks=2580:2580:2580:14001 ;;
    paper-e5) clocks=1800:1800:1800:14001 ;;
    sparse-5090) clocks=2895:2895:2317:13801 ;;
    nominal) clocks=2580:2580:2317:14001 ;;
    matpool) clocks=2895:2895:2317:13801 ;;
    *) echo "Unknown RTX 5090 operating point: $1" >&2; exit 2 ;;
esac
mkdir -- "$2"
cp -L "$src"/{config_ampere_islip.icnt,sass_primary_hints.rules} "$2/"
awk -v clocks="$clocks" '
    $1 == "-gpgpu_clock_domains" { ++seen; $2 = clocks }
    { print }
    END { if (seen != 1) exit 1 }
' "$src/gpgpusim.config" > "$2/gpgpusim.config"
