# Native scheduling and kernel batching

Use these controls to compare an all-Indexer phase followed by all
consumers with a segmented implementation over the same resident
private requests. Retain the [original paired measurement](../README.md)
and its projection unchanged. Use the new single-stream `serial` median
as Native in the core three-arm comparison. Treat the other three Native
policies and the four-policy minimum as separate controls.

| Capture key | Execution |
| --- | --- |
| `serial` | Replay one complete sparse graph per request on a single stream. |
| `pipeline` | Replay one producer and one consumer per request on two streams. Each consumer waits for its own producer. Join both streams before recording the end event. |
| `barrier` | Replay the B producer graphs then the B consumer graphs on one stream. Each graph retains its single-request kernels. |
| `batched` | Replay one graph with a segmented Indexer call, batch-wide mapping where needed and a shared attention grid. The Indexer may issue several kernels and split its scratch space into windows. |

The first two arms reproduce the earlier policies in the same process.
The third isolates phase order using the existing graphs. Only the last
arm uses cross-request kernel batching. A single graph replay does not
establish that distinction. The reader checks CUDA launch symbols and
counts in four separate untimed profiles. Trace order across streams can
vary. The replay code and tests check the stream waits and launch order.

## Ready inputs and costs

Start with B independent histories, the prepared suffix and the same
model weights. Inputs are resident in the layout each arm can consume.
The test harness constructs contiguous segments before timing to reproduce
the storage a caller can allocate before preparation. The per-request
graphs keep the original buffers for independent validation. The test's
peak allocation includes both representations. A caller starting from
incompatible scattered storage would also have to pay any recurring
repacking or movement of history. This experiment assumes no such
migration. Time every ID write, layout conversion after selection, mapping,
gather, attention operation, exposed launch gap and join. Stop only after
the complete batch. Exclude preparation and output projection.

* [CSA](batched_csa.py) uses cumulative query and key lengths, independent
  causal offsets, two rebased private page tables and the sparse MLA
  wrapper with LSE. Local windows and compressed lists remain distinct.
* [DSA](batched_dsa.py) resets the row coordinate at each request. For
  pooled GLM, expand the selected groups and append the visible tail.
  For ERNIE, retain the local window and sink. FP8 consumers use physical
  page slots, including a timed translation for multiple contiguous
  histories. BF16 consumers load a 64-bit private KV base before applying
  a local token offset. Kimi and dots3 run the pinned 32-head operation
  across a two-dimensional grid that reads and writes the final head
  layout directly. The older graph uses separate head groups and copies.
  The observed difference includes this layout optimization.
* Validation restores request-local coordinates only after rejecting
  invalid addresses. Check the original prepared input digest, ordered
  IDs, selected FP32 score bits, maps, output and applicable LSE. Poison
  writable outputs before verification. The scored probe and profiling
  runs are outside the direct timing interval.

## Reproduce

Use the [pinned environment and upstream source](README.md#prepare-the-sources)
and the original confirmed request archive. Choose a fresh local working
directory. Execute the collection on a reserved RTX 5090 with the same
environment and an explicitly verified physical UUID. A functional check
exports no latency samples.

```bash
set -euo pipefail
src=experiments/level2-sm120/e4-operator/native
old="${MAIN:?Set MAIN}/experiments/level2-sm120/e05-operator/results/20261221-prepared-batch/confirmed"
work=${RUN:?Set RUN}
python3 -B "$src/batched.py" pin "$old" "$work/reference"
python3 -B "$src/batched.py" stage "${SGLANG_FILE:?Set SGLANG_FILE}" "$work/bundle"
cp "$src/batched-matrix.sh" "$work/"
```

On the target, enter the staged directory and run the following commands.

```bash
set -euo pipefail
export EXPECTED_UUID=${GPU_UUID:?Select the inventoried RTX 5090}
python3 -B bundle/batched.py run check --uuid "$EXPECTED_UUID" --workload ax --context 1048576
bash batched-matrix.sh bundle reference confirmed
```

Keep incomplete attempts in separate directories. Transfer the verified
raw files and logs to the main checkout's local run archive. Reproduce
the comparison from the repository root.

```bash
python3 -B "$src/test_batched.py" -v
python3 -B "$src/batched_report.py" "$work/confirmed" "$old" "$work/report" --bundle "$work/bundle"
```

Collect 21 blocks after ten warm-ups per arm. Rotate the first position
and reverse the order after each group of four blocks. Use one unmarked
GPU interval per arm per block. A separate marked capture measures
the segmented producer and consumer. The unmarked intervals supply
all speed ratios. Retain B=1 separately. For each offset compare the
median times before taking the median ratio across the three offsets
and the geometric mean across shapes. The earlier policy set uses the
faster median of serial and pipeline. The expanded empirical minimum
also considers barrier and batched. Selecting the fastest observed
policy per case describes an envelope. It does not predict the choices
of an online scheduler.
