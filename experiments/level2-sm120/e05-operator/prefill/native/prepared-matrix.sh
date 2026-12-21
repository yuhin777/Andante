#!/usr/bin/env bash
# Run from the staged directory's parent. Never overwrite a partial collection.
set -euo pipefail
: "${EXPECTED_UUID:?Select a physical RTX 5090 UUID from the inventory}"
bundle=${1:?Provide a staged bundle path}
output=${2:?Provide an unused output path}
mkdir "$output"
for offset in 200000 300000 400000; do
    for context in 131072 262144 524288 1048576; do
        for workload in csa glm ernie kimi mistral ax dots_bf; do
            echo "$(date -u +%FT%TZ) $offset $context $workload"
            python3 -B -u "$bundle/prepared.py" run "$output" --tier confirm \
                --uuid "$EXPECTED_UUID" --offset "$offset" --context "$context" --workload "$workload"
        done
    done
done
