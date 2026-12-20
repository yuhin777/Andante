# E4. RTX 5090 Operator Performance

Measure **Native whole-batch elapsed time** for one synthetic cached-prefill
layer. The interval includes Preparation, Index, ID mapping, Attention,
synchronization, fill and drain through the final output. Each request
appends 1,024 causal BF16 rows to a private prefix with MXFP4 index
operands and all heads under the [workload contracts](../../../doc/workloads.md).
The batch contains four requests at 128 Ki and eight at 256 Ki, 512 Ki and 1 Mi.

## Recompute the measurements

Use Python 3.11.4+ from the repository root with a new output path.
Set `MAIN` to the checkout containing the local archives. The CPU reader
checks the raw RTX 5090 confirmations and the calibration inputs.

```bash
set -euo pipefail
level=experiments/level2-sm120
archive="${MAIN:?Set MAIN}/$level"
python3 -B "$level/e4-operator/run.py" "$archive" "$PWD/build/e4"
cat "$PWD/build/e4/summary.csv"
```

The [reader](run.py) checks GPU identity, profile, request pool, batch,
offset and raw digest across 17 original shapes and 11 additional shapes.
It uses `unmarked_us` from the full batch. CUDA events surround submission
of exactly B requests and completion of the last required output on the
completion stream. Each policy has 21 finite repetitions per offset.
Take the median within each policy and select the faster median at that
offset. Ties use serial. Retain both times and the policy in
`by-offset.csv`. The summary reports the median of the selected times
across three offsets, along with selection counts.

The two measured schedules implement the **same Native operator**.

| Native policy | Ordering |
| --- | --- |
| Serial | One graph per request runs Preparation, Index, mapping and Attention in sequence. |
| Pipeline | One stream executes Preparation and Index per request. A second stream waits for the request and runs mapping and Attention. |

Both schedules prepare each request as it enters the graph. Neither
imposes a barrier after preparing the entire batch. In the marked replay
`first_qk_us` ends at the first request's prepared operands. Subsequent
preparations remain inside that replay's index-to-output interval.
The finite comparison uses the unmarked whole operator. It excludes the
separate warmed throughput windows and includes the final drain.

Use `calibration.json` and `by-offset.csv` for [E5](../e5-projection/README.md).
The latter also holds batch-one diagnostic intervals and per-request
service estimates in microseconds. `prepare_us`, `index_us` and
`consumer_us` come from the marked serial execution, with mapping
included in the consumer. The conversion probe supplies the Andante
input conversion charge. It adds no work to the measured Native time.

## Acquire new measurements

Use the [pinned GPU environment](../e05-operator/prefill/native/README.md#gpu-environment)
and a reserved RTX 5090. The [base protocol](../e05-operator/prefill/native/protocol.md)
covers five workloads at three lengths. The [fixed-batch protocol](../e05-operator/prefill/native/extension.md)
adds A.X-K2 at 256 Ki and dots3-note-prev at 512 Ki. The original
[calibration inputs](../e05-operator/prefill/README.md) supply the board
model. Keep hardware probes, calibration and instruction checks with the
[engineering records](../e04-validation/README.md).

The additional eleven shapes require the [four-length source](../e5-projection/README.md#replay-the-model).
The staged source keeps the [original directory names](../../archive-ids.md).
The following preparation verifies the local archive and prints the plan
without opening a GPU. Start in the repository root with the variables above.

```bash
work="$PWD/build/e4-source"
python3 -B "$level/e5-projection/replay.py" stage "$archive" "$work"
native="$work/source/$level/e05-operator/prefill/native"
python3 -B "$native/matrix.py" --plan
```

On the designated GPU host, use the staged source, the pinned SGLang
module and a new output directory. Set `EXPECTED_UUID` to the reserved
device and record driver, toolkit, packages and board state before and after.

```bash
python3 -B "$native/suite.py" stage --sglang "${SGLANG:?Set SGLANG}" --bundle "$work/bundle"
python3 -B "$native/matrix.py" --bundle "$work/bundle" \
    --uuid "${EXPECTED_UUID:?Set EXPECTED_UUID}" --output "$work/matrix"
```

Keep new confirmations, checks, pilots and audit files together under
their own run ID. The archive reader above is pinned to the recorded
study. New measurements require a matching audit and input manifest.
