#!/bin/bash
set -eu
solo="$HOME/.local/share/remote-rtx5080/runs/v11x-native-1224-s1/artifacts/out"
bash managed.sh joint --solo "$solo" --cut cut.json --predictions predictions.csv
if [[ "$(cat out/exit)" == 0 ]] && python -B reduce.py "$solo" out result; then
    echo 0 > result/exit
else
    mkdir -p result
    echo 1 > result/exit
fi
