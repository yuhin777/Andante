# E4 · Attention and concurrent key reads

Measure a single FlashInfer CSA prefix while a different request reads index keys.
The [optional patch](../../../../../tools/flashgpu-sim/rtx5090/indexer.series)
adds a timing client to the publication runtime. The consumer keeps the seed-713
IDs, BF16 arithmetic, LSE and original launch descriptor. No indexer warp or CTA
runs. This window starts with programmed queries and runs through the last
16-key frame. It excludes score arithmetic, selector stops, ID writes and joins.
Use [E7](../../../e07-design-space/) for complete request projections.

## Build and inputs

Use the [Linux build environment](../../../../../tools/flashgpu-sim/rtx5090/),
Python 3.10+, GNU timeout and util-linux. Work from the repository root on
the RTX 5080 host. The simulation uses eight pinned CPU threads and a 12 GiB
address-space limit per process. Keep the same eight available CPUs for paired
runs. Use fresh build and run directories outside the checkout.

Supply the [registered seed-713 capture](../rtx5090-joint/release-forward.md#seed-713-wave-boundary)
in `INPUTS/seed-713` and the verified production `INPUTS/attention.o`. Supply
the registered executable as `INPUTS/attention_row` when available. Otherwise
the [existing sparse build](../sparse/build.sh) links the prefix launcher.
Keep `NATIVE/blocks.jsonl` and the hardware `bf16.bin` and `lse.bin` under each
`NATIVE/block-01-q{1,85,86}/`. No live hardware reference collection is needed.

```bash
set -eo pipefail
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
tool=tools/flashgpu-sim
idx=$tool/rtx5090/indexer
e4=experiments/level2-sm120/e04-validation/rtx5090/indexer
: "${OUT:?fresh output directory}" "${INPUTS:?registered inputs}" "${NATIVE:?native references}"
mkdir -p "$OUT/cases"
bash "$tool/build.sh" rtx5090 "$OUT/stock"
bash "$tool/build.sh" rtx5090-indexer "$OUT/indexer"
diff -r "$OUT/stock/sparse-5090" "$OUT/indexer/sparse-5090"
cmp "$OUT/stock/runtime-tools.sha256" "$OUT/indexer/runtime-tools.sha256"
bash "$e4/prepare.sh" "$INPUTS" "$OUT/launchers"
g++ -std=c++11 -O2 -Wall -Wextra -Werror "$idx/test_dma.cpp" -o "$OUT/test_dma"
python3 -B "$idx/test_dma.py" "$OUT/test_dma"
python3 -B "$e4/test_analyze.py"
```

Both builds stage the same sparse profile at 2895/2895/2317/13801 MHz
(core, interconnect, L2, DRAM). Only the indexer build reads `ANDANTE_SCAN`.
The driver unsets it for both controls, checks the loader and the sealed
application, verifies all capture files and passes the query count explicitly.
The [prefix wrapper](../sparse/attention_row.cu) keeps the 1,024-row allocations,
128 Ki context, 128 local and 512 compressed slots, 384 threads and 97,936 B
of shared memory. Each case has its own process and staged board.

## Run and check

```bash
replay_prefix() {
    local build=indexer
    if [[ $1 == stock* ]]; then build=stock; fi
    python3 -B "$e4/replay.py" "$1" "$OUT/$build" "$OUT/launchers" \
        "$INPUTS" "$NATIVE" "$OUT/cases/$1${2:+-phase}" "${@:2}"
}
check_window() {
    python3 -B "$e4/analyze.py" "$OUT/cases" "$NATIVE" --through "$1" > "$OUT/$1.json"
}
replay_prefix stock1
replay_prefix off1
replay_prefix smoke
check_window setup
replay_prefix stock85
replay_prefix off85
check_window A
replay_prefix D
check_window D
replay_prefix J
check_window J
replay_prefix P
check_window P
```

Inspect `progress.log` and `simulation.log` every 50,000 core clocks.
The driver stops each process at 35 minutes. Check outstanding sectors,
completed groups, CTA retirement and the simulator's per-stage profiling
before retrying. Never score a partial run. Budget P from the completed J run.

| Case | Attention | Producers and K layout |
| --- | --- | --- |
| stock1, off1 | Q=1 | Publication and patched-disabled controls |
| smoke | Q=1 | Six shared H64 groups per producer |
| stock85, off85 | Q=85 | One 170-CTA wave with both controls |
| D, J | Held Q=1, concurrent Q=85 | Shared H64, 320 groups |
| DP, P | Held Q=1, concurrent Q=85 | Private H64, 320 groups |
| DH32, H32 | Held Q=1, concurrent Q=85 | Shared H32 stress, 576 groups |
| stock86 | Q=86 | Publication wave boundary with 172 CTAs |

The default analysis includes any completed optional cases present. Add
`replay_prefix DP` for the isolated private control. Use `replay_prefix stock86`,
`replay_prefix DH32` and `replay_prefix H32` when the time budget permits.
Investigate either slowdown above 5% or any wait between frames. Repeat a
surprising concurrent case with a half-frame delay, for example
`replay_prefix J --phase`. Run `check_window P` again after extensions.

## Timing and traffic

The [generator](../../../../../tools/flashgpu-sim/rtx5090/indexer/dma.h)
uses four slots and 136 credits per SM. Producer i runs on SM
`floor(i × 170 / 128)` after `floor(i × F / 128)` clocks of skew for
`i = 0..127`. Each frame takes `F = 16 × (4 + H/2)` core clocks. Each
aligned block contains 34 contiguous 32 B sectors. The simulator reserves the
same range after the application's allocations in every enabled case and
issues no host copy to it. Private ranges are consecutive and disjoint.

A native injection burst gets the first opportunity on each SM. A blocked
indexer holds the same sector and reserves the next available core edge.
This local arbitration rule leaves the crossbar's own multi-grant policy
intact. At most one sector enters and one returns per producer per edge.
The request uses the cluster port, real interconnect, sector L2 and DRAM.
A returned tag must match the SM, address, group and sector before it can
restore one credit. The final write enables consumption on the next edge.
The last compute edge releases the slot for refill one edge later.
Only the fixed-latency **test** substitutes a return queue, checking
[every frame boundary](../../../../../model/sm120/frontend/dma.py)
including `34 + L = 3F` and the following clock.

- Attention spans the [observer's](../rtx5090-joint/kernel-boundaries.cc)
  first CTA issue to retirement. Scan time spans common release to the first
  free edge after all producers finish. A held Q=1 issues on that free edge.
  Its cycles are excluded from scan time.
- The [analysis](analyze.py) requires identical outputs and cycles for disabled
  controls, exact simulated BF16 and LSE identity across each prefix, native
  numerical tolerances and complete credit return. Native timing uses the
  median of block medians with a 10% absolute error gate. The optional
  85/86 ratio uses the [existing paired gate](../score-prefix.py).
- Divide each concurrent interval by its matching solo interval. Joint time
  spans first CTA issue through the later completion, including any phase
  delay. The overlap gain is the sum of both solo intervals divided by joint
  time. P needs DP and H32 needs DH32 for that ratio.
- Full-process counters include the trailing Q=1 on isolated runs. The
  `andante_done` line isolates accepted key sectors at L2 and actual DRAM
  read column commands in the K range. A merged miss can serve several
  reads. Count 32 B per logical sector and 64 B per modeled DRAM burst
  (16 beats × 4 B). The aggregate uses disjoint controller read, allocation,
  write and writeback counts. Partition backpressure counts L2 partition
  ticks with insufficient receive slots. DMA retry clocks may overlap
  compute or waits and must never be added to elapsed time.

Archive raw outputs, logs, hashes, progress, analysis and the
[run record](../../../../run-record.md) in the main checkout's E4 results.
These locality extremes do not establish the DRAM fraction of a long prefix.
A delayed group can change the selector watermark, so applying a fixed
aggregate stop count to this stream would give an unsupported estimate.

For launch distributions, address and sharing controls, router interventions
and packet-level checks, see [Diagnosing contention](contention.md).
