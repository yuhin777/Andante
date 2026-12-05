#!/usr/bin/env bash
# Stage the RTX 5080 simulator configuration for a measured board operating point.
set -eu
if [[ $# != 3 ]]; then
    echo "Usage: $0 {paper-e3|paper-e5|sparse-5080} NEW_DIRECTORY RELEASE_SIMULATOR" >&2
    exit 2
fi
src=$(cd "$3/configs/SM120_RTX5090" && pwd)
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

# Measured ProArt RTX 5080 operating points (NCU median for E3/E5; modal active clock for sparse).
case "$1" in
    paper-e3) clocks=2849:2849:2317:14748 ;;
    paper-e5) clocks=2872:2872:2317:14765 ;;
    sparse-5080) clocks=2872:2872:2317:14801 ;;
    *) echo "Unknown RTX 5080 operating point: $1" >&2; exit 2 ;;
esac

mkdir -- "$2"
cp -L "$src"/{config_ampere_islip.icnt,sass_primary_hints.rules} "$2/"
awk -v clocks="$clocks" '
    $1 == "-gpgpu_n_clusters" { ++seen_clusters; $2 = "84" }
    $1 == "-gpgpu_n_mem" { ++seen_mem; $2 = "8" }
    $1 == "-gpgpu_n_sub_partition_per_mchannel" { ++seen_sub; $2 = "8" }
    $1 == "-gpgpu_l1_latency" { ++seen_l1; $2 = "24" }
    $1 == "-gpgpu_cache:dl2" { ++seen_dl2; $2 = "S:256:128:32,L:B:m:L:P,A:192:96,32:0,32" }
    $1 == "-gpgpu_l2_rop_latency" { ++seen_rop; $2 = "340" }
    $1 == "-dram_latency" { ++seen_dram; $2 = "268" }
    $1 == "-gpgpu_clock_domains" { ++seen_clocks; $2 = clocks }
    { print }
    END {
        if (seen_clusters != 1 || seen_mem != 1 || seen_sub != 1 || seen_l1 != 1 || seen_dl2 != 1 ||
            seen_rop != 1 || seen_dram != 1 || seen_clocks != 1) {
            exit 1
        }
    }
' "$src/gpgpusim.config" > "$2/gpgpusim.config"
