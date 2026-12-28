# E9. Cached prefill with measured GPU components

The [component replay](cached/run.py) estimates latency for one ready batch.
Each request has a private resident prefix and 1,024 fresh causal tokens.
Length includes the suffix. Start at embedding and stop at the last on-device
first-token choice. Exclude prefix construction, trace collection, queueing
and decode.

| Workload | Lengths | Component source | Placement |
| --- | --- | --- | --- |
| DeepSeek-V2-Lite-DSA | 32K, 64K, 128K | Trained weights and all 27 layers' hidden states | One stage, or two for 64K B=8 and 128K B=4/8 |
| A.X-K2 | 128K, 256K | Synthetic operators, one dense and 60 routed layers | 32 stages |

Every length uses batches of 1, 2, 4 and 8. Lite at 128K exceeds the training
length. Only the resident Lite shapes have independent full GPU graph checks.
All Andante times and multi-stage placements are projections.

## Compare Native, Andante Serial and Andante Async

[Input checks](cached/measurements.py) require complete measurement inventories,
all eligible Native candidates, ordered request IDs and matching Lite activation
hashes. Select the Native policy that minimizes the sum across the stack for
each shape and offset. The `legacy` label in Lite data denotes a Native CUDA
Top-K kernel. The [independent Lite graph](cached/lite/resident.py) chooses its
own winner. Untimed reference passes check ordered Top-K IDs. Captures check
final logits and greedy choices.

[Both Andante schedules](cached/schedule.py) run the same
[V11 Ports engine](../../../sm120/model/v11/README.md) with one map per request,
original tie order and request-zero isolated attention time. Serial completes
a request before admitting the next one. Async may overlap an independent
request's scan with the current consumer. Both schedules charge the entire
batch, including first wait, gaps and drain. Only A.X-K2 repeats one sparse
layer across the stack. Charge layout conversion and dispatch once per layer.
Each stage boundary adds 6.6 microseconds and a BF16 hidden tensor transfer at
an assumed 25 GiB/s. One batch pays every handoff.

## CPU checks and offline replay

Use Python 3.11+, NumPy, Make and C++17 from the repository root. The tests
need no GPU or archive.

```bash
cached=experiments/level4-serving/e9-serving/cached
make -C sm120/model/v11 -j2 test
python3 -B -m unittest discover -s "$cached"
```

Set `MAIN` to the checkout with the local calibration and capture archives.
Their historical directory names stay unchanged. The archived Lite files
identify the GPU model and software stack but omit the UUID. Only new
captures support checking the physical card against A.X-K2.
Set `OUT` to a fresh path
under `experiments/level4-serving/e9-serving/results/<run-id>/` in that
checkout. Save the source revision and commands with the
[run record](../../run-record.md). Plotting requires Matplotlib.

```bash
level2="$MAIN/experiments/level2-sm120"
runs="$MAIN/experiments/level4-serving/e15-prefill-sensitivity/results"
run="$runs/20261224-v11-component-replay"
fit="$runs/20261224-ax-lite-v11-ports/tables/fit.csv"
python3 -B "$cached/run.py" --archive "$level2" --fit "$fit" --workers 2 \
  --lite "$run/raw" --ax "$run/ax/acquire/fetch-5090" --out "$OUT"
python3 -B "$cached/plot.py" "$OUT" "$OUT/figures"
```

| Output | Interpretation |
| --- | --- |
| `schedules-us.csv` | Per-layer V11 Ports cycles converted to microseconds. First wait, gaps and consumer service sum to the sparse core duration. |
| `policies.csv` | Every measured Native candidate and the selected policy per shape and offset. |
| `pairs.csv` | Full batch times in milliseconds and paired ratios for each input. A.X-K2 crosses three offsets with three common-work seeds. |
| `matrix.csv` | Separate medians of absolute times and ratios. `serial_x` and `speedup` divide Native by Serial and Async respectively. `serial_over_async` isolates the schedule effect. |
| `validation.csv` | Native component predictions versus resident GPU latency, including the measured graph as an alternative speedup numerator. |

The mixed, sparse and whole-batch sensitivity cases divide the selected interval
by 0.85 with Native fixed. The initial V11 iteration, request-zero map
substitution and Lite cache displacement diagnose dependence on cache
assumptions. Keep them separate from the nominal results.

## Collect new components

Use one visible RTX 5090, record its UUID in `EXPECTED_UUID` and keep Python
assertions enabled. Use fresh absolute directories for `RAW` and `KIT`.
[Lite setup](cached/lite/run.sh) specifies the pinned DSA checkpoint and
token preparation. [Native setup](../../level2-sm120/e4-operator/native/README.md)
specifies the pinned SGLang source file and FlashInfer environment. Stage
A.X-K2 where the local E4 reference fingerprints are available. Transfer the
complete kit to the GPU host.

```bash
python3 -B "$cached/ax/stage.py" --sglang "$SGLANG_SOURCE" \
  --operators "$level2/e05-operator/results" --output "$KIT"

# With PyTorch 2.10 cu128, Triton 3.6, safetensors and SM120a nvcc
export EXPECTED_UUID
bash "$cached/lite/run.sh" --help
bash "$cached/lite/run.sh" "$CHECKPOINT_DIR" "$RAW"
bash "$KIT/run.sh" common "$RAW/axcommon/out"

# With the Native PyTorch 2.11 cu130 and FlashInfer environment
bash "$KIT/run.sh" native "$RAW/axnative/out"
```

For the new captures pass `--lite "$RAW" --ax "$RAW"` to the same replay.
Keep the frozen calibration and archive the raw measurements with the run.

## Historical reproduction

Use [d08a910e](https://github.com/yuhin777/Andante/tree/d08a910e6520105e245ec6c4ea09d181f8707a3c/experiments/level4-serving)
for the H200 serving transfer and fixed-factor experiments.
[3adb7839](https://github.com/yuhin777/Andante/tree/3adb7839f22a603f9fc3f76bda956cca77f7fcfc/experiments/level4-serving/e9-serving)
contains the previous cross-version component controls. Follow the matching
checkout's instructions with the original local inputs. For a published
result, use the exact revision and scripts in its run record.
