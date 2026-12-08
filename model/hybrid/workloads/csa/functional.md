# Functional evidence for the B32 comparison

Run the standard-library checker from the repository root on a Linux host with Python 3.10 or later. Pass the **experiments directory** containing the archived run trees. The command stops on missing inputs or failed checks. A successful report contains one record for each final context in Ki tokens. The validation uses no latency value for fitting.

```bash
python3 -B -m unittest discover -s experiments/level2-sm120/hybrid/csa -p test_functional.py
python3 -B experiments/level2-sm120/hybrid/csa/functional.py "$EXPERIMENTS"
```

## Archive contract

The checker reads these paths below `$EXPERIMENTS/level2-sm120`. Replace `K` with 128, 256 and 512. Files remain local. For a new collection, follow the [E4 capture procedure](../../../../experiments/level2-sm120/e04-validation/rtx5090/csa/README.md) and [E5 native procedure](../../../../experiments/level2-sm120/e05-operator/andante/README.md). Stage the resulting files under the same relative names in a separate input tree. The run names below identify the original records. Avoid overwriting them.

| Run | Required inputs |
| --- | --- |
| `e04-validation/results/20261207-csa-O7ugsi6E` | `{native,traces,predictions}/b32-hKk-q1024.json` |
| `e05-operator/results/20261207-b32-5090` | `functional/artifacts/data/hK/manifest.json` |
| `e05-operator/results/20261207-loop-5090` | `fixture/artifacts/data/hK/{manifest.json,ids.bin,local.bin,extra.bin}` |
| Same E5 run | `selector01/artifacts/data/hK.json` |
| Same E5 run | `{fair03,fair04}/artifacts/data/hK/stock.json` |
| Same E5 run | `BENCH/artifacts/data/hK/{native.json,trace.bin}` for the primary trace and the independent repeat |

Native control receipts refer to the initial B32 manifest. The loop capture added explicit LSE. The checker compares both manifests on request-level results, environment, identity, tensor descriptors and all array digests before reading the loop binaries. It binds control receipts to the initial manifest. When reproducing with a single fresh capture, stage the manifest consumed by the native controls in both locations.

The primary trace uses `bench04` at 128K and 256K and `bench03` at 512K. The repeat uses `bench07` with the additional schedule arm. The frozen-ID software control uses `fair03` and the complete graph uses `fair04`. Retain the original prediction file because the capture hashes its exact bytes. The checker uses only its identity and digest. It checks source hashes of the capture script and the shared batch, preparation and reference code against the current tree.

## What a pass establishes

- **Identity and dispatch.** The [E4 oracle](../../../../experiments/level2-sm120/e04-validation/rtx5090/csa/oracle.py) checks hardware, FlashInfer revision and sources, replay digests and native validation coverage. The join requires the same environment across these E4 and E5 records, including board UUID where recorded. Each context uses batch 32, Q1024, seed 713 and 64 heads. For zero-based row `r`, the exclusive raw end is `e = length - 1024 + r + 1`. Valid compressed IDs are in `[0, floor(e / 4))`. The [dispatch model](dispatch.py) must reproduce every observed chunk, useful score count and sampled lane count. The resident path has no EXACT queue. The long path checks the observed queue after each rebased 4,096-row execution. [The collector](../../../../experiments/level2-sm120/e04-validation/rtx5090/csa/execute.py) checks rebased IDs against the complete graph. Any nonempty queue invalidates this timing model.
- **Selection.** [The GPU reference](../../../../experiments/level2-sm120/e05-operator/andante/native/fixture.py) forms bounded dot products with TF32 off and applies the ordered FP32 head reduction. It stable-sorts scores with larger IDs first on ties, then emits the selected 512 IDs in increasing order. The [model selector](../../../../experiments/level2-sm120/e05-operator/andante/selector/selector.py) uses separate fused reduction and radix merges. Its output hash must match the complete stored tensor. The checker re-reads each request and checks strict order, causality, per-request digests and counts of selected appends. Packed two-K64 arithmetic was compared at four positions per row. Scores are absent from the archive, so tie counts cannot be inferred. [Synthetic equal-score cases](../../hardware/andante/tests/score.cpp) exercise ties across merge boundaries separately.
- **Cache and translation.** The successful [native sweep](../../../../experiments/level1-rtx5090/shared-baseline/sweep.py) calls [Batch.validate](../../../../experiments/level1-rtx5090/shared-baseline/batch.py). It checks the appended FP4 index packing, unpacks every newly written local and compressed cache entry, verifies its rounded value and checks the reserved footer byte. This includes unused compressed entries. Reported append coverage is inferred from this execution contract. The offline checker reconstructs consistent, non-aliasing page assignments from every captured access, enforces request isolation and verifies all 64-entry page offsets for the local window `[e - 128, e)` and the selected IDs. It re-hashes the interleaved 640-slot rows read by the consumer. The original GPU check compared against the generated page tables. The archive omits the page generator state and raw cache payloads.
- **Output.** The recorded dense oracle combines rounded logical appends, historical KV, FP32 attention and sinks. Each request must have zero FP8-aware violations, relative RMS below 5% and at most 0.01% misses of the legacy `0.005 + 0.03 × abs(reference)` band. Native BF16 hashes must agree across original, independently selected and persistent runs. The stock launcher exposes signed FP32 base-two LSE with sinks. [Software controls](../../../../experiments/level2-sm120/e05-operator/andante/native/stock_test.py) and [persistent controls](../../../../experiments/level2-sm120/e05-operator/andante/native/measure.py) require bitwise agreement with the stock output and LSE. The checker binds their recorded comparisons and trace bytes to the same manifest. The public BF16-only API does not expose LSE.

The digest and numerical checks follow the independent analytical study's separation of numerical verification from timing. Its historical Q128 LSE checks cannot qualify Q1024. Here, full-batch LSE correctness means equivalence to the finite stock output. No independent dense LSE tensor, per-rank score dump or full-batch instruction replay is claimed. The timing models consume verified functional records. They do not independently regenerate BF16 or LSE.
