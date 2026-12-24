#!/usr/bin/env bash
# Recompute scores in an empty directory, without a GPU or network.
set -eu -o pipefail
p="$(cd "$(dirname "$0")" && pwd)"
t="$(cd "$p/../../e4-operator" && pwd)"
base="$(cd "$1" && pwd)"
mkdir "$2"
d="$(cd "$2" && pwd)"
f="$base/e07-design-space/results/20261224-v11-transfer"
a="$base/e05-operator/results/20261224-v11-transfer"
prior="$base/e07-design-space/results/20261224-v11-contention/projection.csv"
rates="$base/e05-operator/results/20261222-cache/op/ports-5090.json"
n="$a/target"
h="$t/v11-transfer-hybrid"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$t/v11-pressure"
python3 -B "$p/distribution.py" "$f/jobs/v11xf-trace-a/archive/artifacts/out" "$prior" "$d/trace"
diff -qr "$d/trace" "$f/trace"
cmp "$d/trace/targets.csv" "$a/pressure/targets.csv"
for device in 5080 5090; do
    if [[ "$device" = 5080 ]]; then
        pr="$a/pressure/v11xf-press-b/archive/artifacts/out"
        hy="$a/hybrid/v11xf-hybrid-c/archive/artifacts/out"
        ma="$a/hybrid/v11xf-matched-a/archive/artifacts/out"
        so="$a/native/s1/artifacts/out"
        ben="$a/native/j1/artifacts/result/bench.csv"
        pred="$f/nativepred"
    else
        pr="$n/v11xf5090-press-a/archive/artifacts/out"
        hy="$n/v11xf5090-hybrid-b/archive/artifacts/out"
        ma="$n/v11xf5090-matched-a/archive/artifacts/out"
        so="$a/native/target/s1/artifacts/out"
        ben="$a/native/target/j1/artifacts/out/result/bench.csv"
        pred="$f/nativepred5090"
    fi
    python3 -B - "$pr" "$d/pressure$device" <<'PY'
from run import evaluate
from pathlib import Path
import sys
src,out=map(Path,sys.argv[1:])
out.mkdir()
evaluate(src,out)
PY
    for file in metrics.csv points.csv; do cmp "$d/pressure$device/$file" "$pr/$file"; done
    python3 -B - "$t/v11-transfer" "$so" "$pred" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from freeze import require
s,p=map(Path,sys.argv[2:])
require(s,p/'predictions.csv',p/'cut.json')
PY
    python3 -B "$p/native.py" score --solo "$so" --bench "$ben" --pred "$pred" --out "$d/native$device"
    python3 -B "$h/check.py" "$hy" "$d/hybrid$device"
    bash "$h/check_windows.sh" "$ma" "$d/matched$device"
    for group in native hybrid matched; do diff -qr "$d/$group$device" "$f/$group$device"; done
done
pr8="$a/pressure/v11xf-press-b/archive/artifacts/out"
pr9="$n/v11xf5090-press-a/archive/artifacts/out"
hy8="$a/hybrid/v11xf-hybrid-c/archive/artifacts/out"
hy9="$n/v11xf5090-hybrid-b/archive/artifacts/out"
ma8="$a/hybrid/v11xf-matched-a/archive/artifacts/out"
ma9="$n/v11xf5090-matched-a/archive/artifacts/out"
rep="$a/hybrid/v11xf-matched-repeat/archive/artifacts/out"
python3 -B "$p/count.py" "$pr8" "$d/count"
python3 -B "$p/summarize.py" --projection "$prior" --ledger "$d/trace/ledger.csv" \
   --out "$d/analysis" --pressure5080 "$pr8" --pressure5090 "$pr9" \
   --native5080 "$d/native5080" --native5090 "$d/native5090" \
   --hybrid5080 "$hy8" --hybrid5090 "$hy9" --matched5080 "$ma8" --matched5090 "$ma9"
python3 -B "$p/exposure.py" --pressure "$pr9" --hybrid "$hy9" --matched "$ma9" --ports "$rates" \
   --before "$ma8" --repeat "$rep" --out "$d/diagnostic"
python3 -B "$p/recount.py" "$ma8" "$rep" "$d/recount"
for dir in count analysis diagnostic recount; do diff -qr "$d/$dir" "$f/$dir"; done
echo "Reproduced transfer distributions, timing scores, range audits and fixed-path sensitivities."
