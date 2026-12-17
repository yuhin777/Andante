#!/usr/bin/env bash
# Paired CSA only. HEAD_BATCHES counts M8 batches, two per resident cohort.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-}
history=${2:-}
batches=${3:-}
if [[ $# != 3 || ! $history =~ ^(24576|90112)$ || ! $batches =~ ^(2|4|8)$ ]]; then
    echo 'Usage: assemble.sh OUT {24576|90112} {2|4|8}' >&2
    exit 2
fi
# The reference binary remains the default. All five consumer images receive
# the same scheduling options. Only the shared Main reads these defines.
case ${CSA_SCHEDULE:-reference} in
    reference) overlap=0; ahead=0; exp8=0 ;;
    exp8)      overlap=0; ahead=0; exp8=1 ;;
    map)       overlap=0; ahead=1; exp8=0 ;;
    overlap)   overlap=1; ahead=0; exp8=0 ;;
    combined)  overlap=1; ahead=1; exp8=1 ;;
    *) echo "Unknown CSA_SCHEDULE" >&2; exit 2 ;;
esac
case ${CSA_SCORES:-ddr} in
    ddr) local_scores=0 ;;
    smem) local_scores=1
        if ((history != 24576 || batches == 8)); then
            echo "SMEM scores require the 24 Ki CSA H16 or H32 profile" >&2
            exit 2
        fi ;;
    *) echo "Unknown CSA_SCORES" >&2; exit 2 ;;
esac
case ${CSA_HISTOGRAM:-scalar} in
    scalar) hist4=0 ;;
    unroll4) hist4=1
        if ((!local_scores)); then
            echo "Unrolled histogram requires SMEM scores" >&2
            exit 2
        fi ;;
    *) echo "Unknown CSA_HISTOGRAM" >&2; exit 2 ;;
esac
# Select the resident Top-512 for the diagnostic, the tiled path for 88 Ki.
if ((history == 24576)); then resident=1; else resident=0; fi
source "$here/../common/build-images.sh"
build_images "$here" "$out" "$local_scores" "$hist4" \
    -DHISTORY="$history" -DHEAD_BATCHES="$batches" -I"$here" -DCSA_TOPK_12K="$resident" \
    -DCSA_OVERLAP="$overlap" -DCSA_AHEAD="$ahead" -DCSA_EXP8="$exp8"
