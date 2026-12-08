# Foreground delay under concurrent warp activity

[corun.cu](corun.cu) asks whether a dependent load slows down when other
warps issue identical requests on the same SM, even when the modeled
links and credits have spare capacity. Separate arithmetic neighbors
test for effects from concurrent execution without extra payload reads.
The probe uses synthetic chains and supplies no calibration parameters.

## Layout and intervals

Each of 170 CTAs runs 1, 4 or 8 foreground warps. A solo launch has no
other warps. The four other arms append 4 or 8 load warps or 4 or 8
arithmetic warps. A 52 KiB shared reservation limits residency to one
CTA per SM. The executable checks occupancy, local memory use and 170
distinct SM IDs on each launch. Foreground warp IDs and addresses stay
fixed within each contrast.

Let `S = 170 × 16 × 32` words. Lane `l` in warp `w` of CTA `b` starts at
word `(170w + b) × 32 + l`. Each word at index `i` contains
`(i + S) mod (S × span)`. Thus every load returns the next absolute
word index. Each warp requests an aligned 128-byte row with one
`ld.global.cg.u32` per lane. Rows never overlap across active warps.
The fixed stride reserves slots for absent warps, and all 32 lanes
stay in bounds on wraparound. The host checks the last returned index
against the initial index plus `(8191 mod span) × S` for every lane.

| Intended regime | Rows per warp | Allocation | Useful grid footprint per active load warp per SM |
| --- | ---: | ---: | ---: |
| Warm L2 | 64 | 21.25 MiB | 1.328125 MiB |
| DRAM stream | 8192 | 2720 MiB | Just under 170 MiB |

The small ring wraps repeatedly. In the large ring each warp reads
8191 distinct rows, exceeding 96 MiB across the grid even in the
smallest solo case. There is no cache flush. Prior launches, ordering,
prefetch and replacement may influence residency. The cache modifier
and geometry alone establish neither hit rates nor transaction counts.

Arithmetic warps execute 256 dependent unsigned multiply-adds per step
using the recurrence `x = 1664525x + 1013904223` modulo 2³². The host
checks every result by exponentiating the affine transform. The low
five bits repeat every 32 operations. In both loops a warp vote on
these bits consumes the last result before the end timestamp. A CTA
barrier precedes the per-warp start timestamps. The next CTA barrier
and all result stores follow the per-warp endpoints. The foreground
clock therefore excludes the wait for slower arithmetic neighbors.

The CSV retains each CTA's upper median foreground warp duration in
`clock64` cycles, the same warp's global timer interval in nanoseconds,
the longest foreground duration and the window from first foreground
start through last foreground end. Overlap counts cycles in that window
when **all** auxiliary warps are between their own timestamps. Clocks
are compared only within a CTA. Partial overlap weakens the sustained
population assumption. An interval includes scheduling stalls and loop
control. It does not establish continuous instruction issue.

## Collection

Use the [standalone CUDA environment](README.md) from
`model/sm120-analytical` with a dedicated RTX 5090 as device zero.
Set `RUN` to a new absolute scratch directory and supply
`ANDANTE_REVISION` for a source copy outside Git.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
cp probes/corun.cu "$RUN/"
cd "$RUN"
{
    printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    nvidia-smi -q
    nvcc --version
    cuobjdump --version
} > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v corun.cu -o corun 2>build.log
cuobjdump -sass corun | gzip -n > corun.sass.gz
./corun > probe.csv 2>check.log
grep '^PASS ' check.log
test "$(wc -l < probe.csv)" -eq 45901
sha256sum corun.cu corun corun.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
sha256sum -c SHA256SUMS
```

Retain source, build, disassembly, raw samples, environment, commands
and validation notes under `corun01/` in the main checkout's local E4
run. Inspect the SASS for the load recurrence, the independent arithmetic
loop, final vote and clock reads before the CTA join. Two unreported
warm-ups and nine measured repetitions run per configuration. The five
arms rotate by repetition within each foreground size. Foreground sizes
and footprints run in fixed order. Every launch includes host validation.

## CPU report

From `model/sm120-analytical`, use Python 3.10 or newer with an existing
independent hardware database and a fresh report path.

```bash
python3 corun_check.py "$DATA/corun01" "$DB" "$REPORT"
```

[corun_check.py](../corun_check.py) checks source identity, manifest,
validation marker, spill diagnostics, load presence, launch order,
placement and intervals. Each launch contributes the median across
CTAs of their upper median foreground durations divided by 8191.
The report pairs each launch with solo at the same footprint,
foreground width and repetition. It gives the median, median absolute
deviation and range of these ratios, all individual pairs, overlap
fractions and the clock cross-check in MHz.

Let `N` count load warps per SM and `D` be the database latency of the
intended tier. A customer represents one warp per SM across the grid.
Its service time `S` is 170 × 128 bytes divided by the minimum of L2
and fabric bandwidths, also including DRAM bandwidth for the stream.
The local credit bound is `C = 4ND / mlp` for four sectors per warp.

- The envelope predicts `max(D, NS, C)` cycles per step.
- The closed queue predicts `max(engine.response(N, D, S), C)`.
- Each predicted slowdown divides the concurrent prediction by its solo
  counterpart. Both predict unity for arithmetic neighbors. Their issue
  cost is outside these memory-only hypotheses.

The report scores all load contrasts and arithmetic controls separately
by tier. It also scores the subset with both `NS < D` and `C < D`.
These are modeled bounds, not measured utilization. Each score averages
`abs(predicted ratio / observed median ratio - 1)` with equal weight
per contrast. A smaller error for one hypothesis in this regular,
coalesced workload cannot establish a queue law for scattered requests,
mixed cache tiers or heterogeneous producer and consumer groups.
