# Development controls for the EXACT rescan

[forced.py](forced.py) exercises the same H64 ragged entry as the
[E2 control](../../../experiments/level1-rtx5090/e2-selection/forced.py).
The production FlashInfer checkout stays unchanged. The driver verifies
pinned SHA-256 identities and applies only the host binding hunks from
[E2](../../../experiments/level1-rtx5090/e2-selection/indexer.patch) to a
private copy. The stock device header stays byte-identical. A distinct JIT
module exposes the launch mask using the original optimization and numeric
flags. This requires the same Python, CUDA, NVML, TVM FFI and FlashInfer
environment as [native.py](native.py), plus Ninja and patch.

From an isolated RTX 5090 run directory, place the pinned checkout in
`fi/`, the prepared environment in `env/`, the fixture in
`shared-baseline/`, and the model, including `protocol.json`, in
`sm120-analytical/`. Copy the E2 patch to `indexer.patch`. Run the
following commands with fresh smoke and measurement locations.

```sh
mkdir -p tmp
source sm120-analytical/probes/env.sh
python sm120-analytical/probes/forced.py forced --patch indexer.patch --build-only
python sm120-analytical/probes/forced.py smoke --patch indexer.patch --only b2-q64-h224k-random
python sm120-analytical/probes/forced.py forced --patch indexer.patch
```

The only configurations admitted by this driver come from the frozen
development split. Each long-history shape uses both random and physically
linear page tables with identical logical history. Each input fits one SCAN
chunk. The driver checks the original FlashInfer ID output and the staged
binding before perturbing the threshold.

* For four passes, preserve the input and replace only the last row's
  sampled threshold by positive infinity. All finite scores miss. Three
  score digits and collection recover the original winners.
* For seven passes, additionally zero all 64 head weights on that row
  **before** obtaining its stock reference. All visible scores tie. A
  finite threshold intervention is unnecessary to induce overflow here.
  Using the same infinite threshold in both controls gives a known empty
  initial candidate list. The tied count exceeds capacity and requires
  three additional ID digits. The expected ascending IDs are the last
  512 visible keys.

The driver requires one flagged row, the requested value of the device's
`need_ids` bit, an empty secondary queue and bitwise agreement with stock
winners. It compares B1 fused mapping against stock count and mapping.
A different natural queue is reported for the unforced inputs. An extra
flagged row surviving the intervention fails the experiment.

Each `B1-<shape>-exact{4,7}.work.json` is untimed and compatible with
[predict.py](../predict.py). It contains physical slots, initial candidate
counts and the exact pass map. The flagged row's initial count follows from
its forced threshold. Finalization clears its counter, and the later
collection count is kept only in the measurement record. The sibling
`.json` binds the sidecar by hash, records the device, fixture and winner
identities and stores raw CUDA event samples, median and MAD in
microseconds under `exact`.

The CUDA graph places external events immediately before and after the
cooperative EXACT grid including its fused finalization. Each replay
restores the queue, counter, initial state and cleared histogram, poisons
the pending ID row, then verifies all IDs outside the interval. Three
warmups precede 21 retained samples. Compare with the sum of the model's
`exact_0` and `exact_0_*` phase durations. These measurements establish
a forced stage boundary only. They do not measure natural fallback
frequency, the complete operator, BF16 outputs or FP32 LSE and cannot
satisfy those separate acceptance gates.
