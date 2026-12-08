# Native SM120 streaming copy

This workload measures a single coalesced global-memory copy kernel. It needs
a desktop RTX 5090, Linux and a CUDA toolkit with native SM120 support. It
uses the CUDA runtime alone and has no attention or simulator dependencies.

From the checkout root, set `R` to a new scratch directory outside the tree
and choose an idle GPU. The example selects physical device 0.

```bash
set -euo pipefail
mkdir "$R"
src=experiments/level2-sm120/hybrid/copy/probe.cu
nvcc -O3 -std=c++17 -arch=sm_120 "$src" -o "$R/probe"
CUDA_VISIBLE_DEVICES=0 "$R/probe" "$R/copy.json"
```

The probe checks the model name, compute capability, SM count and L2 size
of visible device 0. It allocates two 768 MiB buffers and a status word.
A CUDA failure, wrong device, data mismatch, invalid duration or output
error returns nonzero. Output is created exclusively after all trials pass.
Retain the source revision, build command, compiler version, device UUID,
clock and power settings and concurrent-load conditions with the capture.
Keep the result in the main checkout's local E04 validation run directory.

## Protocol

| Role | Payload per copy | Logical bytes transferred |
| --- | ---: | ---: |
| Calibration | 256 MiB | 512 MiB |
| Calibration | 768 MiB | 1536 MiB |
| Holdout | 512 MiB | 1024 MiB |

All payloads exceed the target's 96 MiB L2. The two calibration sizes bracket
the unseen size. Fix the model and its parameters from calibration data
before scoring the holdout. All three sizes share a GPU session, so this
tests interpolation across sizes, not transfer across devices or sessions.

Each of five warmup rounds and 21 measured rounds visits every size once,
rotating the first size by one position per round in table order. Before
each launch, a separate kernel fills the source with a trial-specific
permutation of word indices and fills the destination with its bitwise
complement. Each thread of the timed kernel copies one aligned 16-byte
vector with 256 threads per block. CUDA events on the same default stream
bracket exactly one copy kernel, after initialization and before validation.
After the stop event completes, a separate kernel checks every 32-bit word
in both buffers against the expected pattern, including during warmup.

The `sm120-copy-v1` JSON stores the device identity, CUDA driver and runtime
version integers, warmup and sample counts, and a `validated` flag for the
data checks. Each entry in `cases` records its `role`, one-way `size_bytes`,
`traffic_bytes` for one read plus one write, and the 21 raw `elapsed_ms`
values in chronological order for that size. Effective bandwidth in decimal
GB/s is `traffic_bytes / (elapsed_ms * 1e6)` per sample. This is logical
traffic. The probe neither flushes caches nor measures physical DRAM bytes.

## Prepare, predict and score

Use Python 3.10 or later at the checkout root. Keep all four JSON files
with the run. The preparation step uses only the calibration durations.
The scorer checks that the saved result reproduces the request before
opening the holdout timing series for comparison.

```bash
C=experiments/level2-sm120/hybrid/copy
python3 -B "$C/evaluate.py" "$R/copy.json" "$R/request.json"
python3 -B -m model.hybrid predict "$R/request.json" "$R/prediction.json"
python3 -B "$C/evaluate.py" "$R/copy.json" "$R/score.json" --score "$R/prediction.json"
python3 -B -m unittest discover -s "$C"
```

For each calibration size divide twice the payload bytes by the median
event duration in milliseconds and by one million. Take the median of the
two rates. The [copy adapter](../../../../model/hybrid/workloads/copy/__init__.py)
charges `ceil(2 × size_bytes × core_mhz / (1000 × logical_gbs))` cycles.
It accepts 4 KiB aligned sizes strictly inside the calibration range.
The signed error is `100 × (predicted_ms / measured_ms − 1)`.
