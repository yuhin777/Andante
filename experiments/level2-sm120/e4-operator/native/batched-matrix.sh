#!/usr/bin/env bash
# Each process owns one private pool and repeats all four schedules on it.
set -euo pipefail
: "${EXPECTED_UUID:?Select the RTX 5090 UUID from its physical inventory}"
bundle=${1:?Provide the staged bundle}
reference=${2:?Provide the pinned reference directory}
output=${3:?Provide an unused output directory}
mkdir "$output"
failed=0
for offset in 200000 300000 400000; do
    for context in 131072 262144 524288 1048576; do
        for workload in csa glm ernie kimi mistral ax dots_bf; do
            echo "$(date -u +%FT%TZ) $offset $context $workload"
            if ! python3 -B -u "$bundle/batched.py" run "$output" --tier confirm \
                --reference "$reference" --uuid "$EXPECTED_UUID" --offset "$offset" \
                --context "$context" --workload "$workload"; then
                echo "Failed $offset $context $workload" >&2
                failed=$((failed + 1))
                if ((failed >= 3)); then exit 1; fi
            fi
        done
    done
done
test "$failed" = 0
