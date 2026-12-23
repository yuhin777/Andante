# Internal check · One CSA attention wave with concurrent index-key reads

Replay FlashInfer attention with frozen seed-713 IDs while **another request**
streams keys through 128 simulated producers. The optional client models the
[direct-fill key ring](../../../../../doc/sm120/datapath.md#key-delivery)
after query programming. It occupies no native warps, registers or CTA slots.
It excludes score arithmetic, selection pauses, ID stores and request joins.
See [E5](../../../e5-projection/README.md) for complete request projections.

## Build and inputs

Use Bash at the checkout root on the RTX 5080 host. The simulation is CPU-only.
Follow the [Linux requirements and pinned ZIP instructions](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime)
for GCC 13, CUDA 13.2 and build packages. Include GNU coreutils, util-linux,
Python 3.10+ and NumPy 1.22+ for the tests and packet analysis.
Set three absolute paths outside the checkout.

| Variable | Required contents |
| --- | --- |
| `OUT` | New directory for builds, cases and scores. |
| `INPUTS` | Full `seed-713/` capture including `manifest.json`, tensors and device images, plus `attention.o`. See the [fixture procedure](../sparse/) and [registered hashes](../sparse/registered.sha256). |
| `NATIVE` | The [RTX 5090 reference](../rtx5090-joint/release-forward.md#seed-713-wave-boundary) with `blocks.jsonl` and `block-01-q{1,85,86}/{bf16,lse}.bin`. |

[Preparation](prepare.sh) reuses the registered `INPUTS/attention_row` if supplied.
Otherwise it links the prefix launcher with the registered object. Both paths
check the production PTX and CUBIN. Relinking can change the host executable
hash. Keep a single sealed launcher throughout. [Replay](replay.py) pins the
capture and timing manifest digests and checks the loader, library, timing
helper and board. No live reference GPU or projection archive is required.

```bash
set -eo pipefail
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
tool=tools/flashgpu-sim
idx=$tool/rtx5090/indexer
e4=experiments/level2-sm120/e04-validation/rtx5090/indexer
: "${OUT:?new directory}" "${INPUTS:?registered inputs}" "${NATIVE:?native references}"
mkdir "$OUT"
mkdir "$OUT/cases"
bash "$e4/prepare.sh" "$INPUTS" "$OUT/launchers"
bash "$tool/build.sh" rtx5090 "$OUT/stock"
bash "$tool/build.sh" rtx5090-indexer "$OUT/indexer"
for profile in paper-e3 paper-e5 sparse-5090; do
    diff -r "$OUT/stock/$profile" "$OUT/indexer/$profile"
done
cmp "$OUT/stock/artifact.txt" "$OUT/indexer/artifact.txt"
cmp "$OUT/stock/runtime-tools.sha256" "$OUT/indexer/runtime-tools.sha256"
(cd "$tool/rtx5090/patches"
 sha256sum $(cat ../release.series ../timing.series) | cmp - "$OUT/stock/patches.sha256"
 sha256sum $(cat ../release.series ../timing.series ../indexer.series) | cmp - "$OUT/indexer/patches.sha256")
g++ -std=c++11 -O2 -Wall -Wextra -Werror "$idx/test_dma.cpp" -o "$OUT/test_dma"
python3 -B "$idx/test_dma.py" "$OUT/test_dma"
python3 -B -m unittest discover -s "$e4"
```

Both builds use the publication release and timing series. Only the second
appends [indexer.series](../../../../../tools/flashgpu-sim/rtx5090/indexer.series)
and copies the three client sources. Compare `sources.sha256` across build
locations since the ELF embeds build paths. Only the DMA unit test supplies
fixed returns. It checks every [v4 frame boundary](../../../../../sm120/model/frontend/dma.py),
including `34 + L = 3F` and the following clock, and tests backpressure,
reordered writes, stale tags and first legal reuse.

## Run and check

Reserve eight CPUs and 12 GiB per process. Use the same CPU set for paired
runs. The first eight available CPUs are pinned. Each invocation creates a
fresh case directory and compiles the [retirement observer](../rtx5090-joint/kernel-boundaries.cc)
against that simulator. Continue in the same Bash shell.

```bash
replay_prefix() {
    local build=indexer
    if [[ $1 == stock* ]]; then build=stock; fi
    python3 -B "$e4/replay.py" "$1" "$OUT/$build" "$OUT/launchers" \
        "$INPUTS" "$NATIVE" "$OUT/cases/$1"
}
check_window() {
    python3 -B "$e4/analyze.py" "$OUT/cases" "$NATIVE" --through "$1" > "$OUT/$1.json"
}
for mode in stock1 off1 smoke; do replay_prefix "$mode"; done
check_window setup
for mode in stock85 off85; do replay_prefix "$mode"; done
check_window A
for mode in D J P; do replay_prefix "$mode"; check_window "$mode"; done
```

| Cases | Attention and key stream |
| --- | --- |
| `stock1`, `off1`, `smoke` | Q1 publication and disabled controls, then six H64 groups. |
| `stock85`, `off85` | Q85 publication and disabled controls, 170 CTAs. |
| `D`, `J` | Shared H64, 320 groups. Hold Q1 until the scan finishes in D. Run Q85 concurrently in J. |
| `DP`, `P` | Same pair with 128 disjoint K ranges. P needs DP for the scan ratio. |
| `DH32`, `H32` | Shared stress pair with 576 H32 groups and the original CSA consumer. |
| `stock86` | Q86 wave boundary, 172 CTAs. Use the same CPUs as `stock85`. |
| `drain` | Delay the smoke stream until after CTA retirement to check continued progress and final drain. |

Run optional cases with `replay_prefix DP`, for example. Use `J-phase`,
`P-phase` or `H32-phase` to delay the entire stream by half a frame.
Rerun `check_window P` to include every optional directory present.
[Contention controls](contention.md) vary producer starts independently.

Each process records `run.json`, `runtime.txt`, `simulation.log`, `progress.log`,
`simulation.exit`, `wall.txt`, BF16/LSE arrays and `score.json`. Check progress
every 50,000 core clocks. Timeout sends TERM at 2,097 seconds and allows
three seconds to exit. On failure retain the directory, inspect outstanding
sectors, group progress, retirement and the last simulator stage, then retry
in a fresh directory after diagnosis. Never score partial runs.

## Timing and acceptance

The [prefix](../sparse/attention_row.cu) keeps the 1,024-row allocations,
128 Ki context, 128 local and 512 compressed slots, 384 threads and 97,936 B
shared memory per CTA. The staged sparse clocks are 2895/2895/2317/13801 MHz
for core, interconnect, L2 and DRAM. Producer i runs on SM `floor(170i/128)`
with skew `floor(iF/128)`, F = 576 or 320. Each group reads 34 aligned 32 B
sectors from cold storage reserved after the last application allocation.

A native burst gets first use of the SM port. A blocked request keeps its
tag and reserves the next available edge. At most one sector enters and one
commits per producer per edge through the real interconnect, L2 and DRAM.
Four slots permit 136 outstanding sectors. A matching write returns one
credit. Consumption starts on the edge after the last write, and refill on
the edge after the final compute edge. Retries may overlap computation.

- [Analysis](analyze.py) rechecks scores, exact simulated output identity
  per prefix, disabled cycles and traffic, sector balance and zero outstanding
  credits. The [native gate](../rtx5090-joint/score-release-q1.py) requires
  finite outputs, BF16 absolute error ≤ `0.005 + 0.03 |reference|` per element,
  relative RMS < 0.05 and maximum LSE error ≤ 1e−5. Compare active clocks
  against the median of 21 block medians of 21 samples, within 10% in time.
  The [Q86/Q85 gate](../score-prefix.py) checks 5% ratio error and direction.
- Attention runs from first CTA issue to retirement. Scan time includes
  skew and waits through the first free edge after the last group. Held
  grids issue then and contribute only to process-wide counters. Divide each
  joint duration by its own solo control. Overlap is the interval intersection.
  Gain divides the sum of solo times by the span from first issue to the
  later finish. Investigate any recurring stall or slowdown above 5%.
- Archive raw evidence, build manifests, scores and the [run record](../../../../run-record.md)
  under `experiments/level2-sm120/e04-validation/results/<run-id>/` in the
  main checkout. A short-window ratio cannot establish hardware throughput,
  long-prefix reuse or selection timing.
