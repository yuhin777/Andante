#!/usr/bin/env bash
# Start in the V11 checkout. All destinations must be new.
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo "usage: replay.sh E4_RESULTS E5_RESULTS V10_PAIRS NEW_OUT WORKERS" >&2
  exit 2
fi
e4=$(cd "$1" && pwd)
e5=$(cd "$2" && pwd)
ref=$3
mkdir "$4"
out=$(cd "$4" && pwd)
n=$5
p=experiments/level2-sm120/e5-projection/v11
d=sm120/model/v11
b="$out/bin"
mkdir -p "$b"
make -C "$d" OUT="$b" test "$b/inspect" "$b/scan"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
for panel in train test; do
  python3 "$p/score_probes.py" --probe "$b/probe" --panel "$e4/benchmark/$panel" \
    --train "$e4/benchmark/train" --workers "$n" --out "$out/$panel"
done
mkdir "$out/scan"
"$b/scan" > "$out/scan/predictions.csv"
python3 "$p/scan_score.py" "$out/scan/predictions.csv" "$e4/scan/summary/scan.csv" "$out/scan/scored.csv"
if [[ -e "$e4/scan4/summary/scan.csv" ]]; then
  mkdir "$out/scan4"
  # Post hoc gate-fidelity diagnostic. Keep the original prior intact.
  sed -e 's/shift\*keys\*p\/4/4*shift*keys*p\/4/' \
      -e 's/trace(keys\*p+lag+1)/trace(4*keys*p+lag+1)/' \
      -e 's/trace.add(cycle+lag/trace.add(4*cycle+lag/' "$d/scan.cpp" > "$out/scan4/stretched.cpp"
  make -C "$d" OUT="$b" VPATH="$out/scan4" 'CXXFLAGS=-O3 -Wall -Wextra -Werror -pedantic -I.' "$b/stretched"
  "$b/stretched" > "$out/scan4/predictions.csv"
  python3 "$p/scan_score.py" "$out/scan4/predictions.csv" "$e4/scan4/summary/scan.csv" "$out/scan4/scored.csv"
fi
inputs="$e5/../20261222-contention/input"
python3 "$p/traffic.py" --engine "$b/main" --maps "$e5/maps" --original "$inputs/counters.csv" \
  --out "$out/fit" --workers "$n"
python3 "$p/holdout.py" --engine "$b/main" --root "$e4/main" \
  --coefficients_csv "$out/fit/calibration.csv" --out "$out/new"
common=(--maps "$e5/maps" --inputs "$inputs" --calibration "$out/fit/calibration.csv"
  --anchors "$out/fit/historical.csv" --workers "$n")
for panel in nominal single sensitivity; do
  python3 "$p/projection.py" --engine "$b/main" "${common[@]}" --panel "$panel" \
    --reference "$ref" --out "$out/$panel"
done
python3 "$p/inspect_grid.py" --engine "$b/inspect" "${common[@]}" \
  --nominal "$out/nominal/runs.csv" --out "$out/inspect"
python3 "$p/summarize.py" --replay --e4 "$out" --e5 "$out" --out "$out/analysis"
